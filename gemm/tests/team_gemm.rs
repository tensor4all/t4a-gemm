//! Team-driven parallel GEMM entry with caller-supplied per-domain and per-member packing memory
//! (t4a-gemm#31, NUMA workspace v1 spec §5 & §9).
//!
//! Covers:
//! - bit-for-bit identity against `gemm_with_stack(..., Parallelism::None)` across 1 domain (1 and
//!   multiple participants) and multiple domains (contiguous, non-contiguous Spread D6, unequal
//!   widths), for `f64`, `f32`, `c64`, `c32`, with poisoned uninitialised scratch buffers;
//! - zero heap allocation and zero thread-local (`L2_SLAB` / `PACK_BUF`) touches from the very
//!   first call on fresh worker threads (verified with a counting `GlobalAlloc` + positive
//!   control);
//! - two-domain write isolation under a recording test fork: neither the leader nor the other
//!   domain ever writes a domain's panel, and `member_storage(p)` is only called inside `fork.run`
//!   by participant `p`;
//! - shape-dependent `gemm_team_scratch` query and exact-size buffer bounds with canaries;
//! - more participants than tiles across multiple `kc` depth blocks (no barrier deadlock).

use gemm::dyn_stack::{MemBuffer, MemStack};
use gemm::{
    c32, c64, gemm_scratch, gemm_team, gemm_team_scratch, gemm_with_stack, DomainSlot, Fork,
    Parallelism, TeamScratch,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};

struct Counting;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static COUNTED: Cell<bool> = const { Cell::new(false) };
}

fn counted() -> bool {
    COUNTED.try_with(|c| c.get()).unwrap_or(false)
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if counted() {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if counted() {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if counted() {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

static TURN: Mutex<()> = Mutex::new(());

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

trait Scalar: Copy + PartialEq + core::fmt::Debug + Send + Sync + 'static {
    const COMPLEX: bool;
    fn sample(rng: &mut Rng) -> Self;
    fn bits(self) -> (u64, u64);
}
impl Scalar for f64 {
    const COMPLEX: bool = false;
    fn sample(rng: &mut Rng) -> Self {
        rng.unit()
    }
    fn bits(self) -> (u64, u64) {
        (self.to_bits(), 0)
    }
}
impl Scalar for f32 {
    const COMPLEX: bool = false;
    fn sample(rng: &mut Rng) -> Self {
        rng.unit() as f32
    }
    fn bits(self) -> (u64, u64) {
        (self.to_bits() as u64, 0)
    }
}
impl Scalar for c64 {
    const COMPLEX: bool = true;
    fn sample(rng: &mut Rng) -> Self {
        c64::new(rng.unit(), rng.unit())
    }
    fn bits(self) -> (u64, u64) {
        (self.re.to_bits(), self.im.to_bits())
    }
}
impl Scalar for c32 {
    const COMPLEX: bool = true;
    fn sample(rng: &mut Rng) -> Self {
        c32::new(rng.unit() as f32, rng.unit() as f32)
    }
    fn bits(self) -> (u64, u64) {
        (self.re.to_bits() as u64, self.im.to_bits() as u64)
    }
}

#[derive(Clone, Copy, Debug)]
struct Layout2 {
    row_major: bool,
    pad: usize,
    rev_rows: bool,
    rev_cols: bool,
}
impl Layout2 {
    const PLAIN: Self = Self {
        row_major: false,
        pad: 0,
        rev_rows: false,
        rev_cols: false,
    };
    fn sample(rng: &mut Rng) -> Self {
        Self {
            row_major: rng.below(2) == 0,
            pad: [0, 0, 3][rng.below(3)],
            rev_rows: rng.below(4) == 0,
            rev_cols: rng.below(4) == 0,
        }
    }
    fn strides(self, rows: usize, cols: usize) -> (usize, isize, isize, isize) {
        let (mut rs, mut cs, len) = if self.row_major {
            let ld = cols + self.pad;
            (ld as isize, 1, rows.max(1) * ld)
        } else {
            let ld = rows + self.pad;
            (1, ld as isize, cols.max(1) * ld)
        };
        let mut off = 0isize;
        if self.rev_rows && rows > 0 {
            off += (rows - 1) as isize * rs;
            rs = -rs;
        }
        if self.rev_cols && cols > 0 {
            off += (cols - 1) as isize * cs;
            cs = -cs;
        }
        (len.max(1), off, rs, cs)
    }
}

struct Mat<T> {
    buf: Vec<T>,
    off: isize,
    rs: isize,
    cs: isize,
}
impl<T: Scalar> Mat<T> {
    fn new(rng: &mut Rng, rows: usize, cols: usize, layout: Layout2) -> Self {
        let (len, off, rs, cs) = layout.strides(rows, cols);
        Self {
            buf: (0..len).map(|_| T::sample(rng)).collect(),
            off,
            rs,
            cs,
        }
    }
    fn ptr(&self) -> *const T {
        self.buf.as_ptr().wrapping_offset(self.off)
    }
    fn ptr_mut(&mut self) -> *mut T {
        self.buf.as_mut_ptr().wrapping_offset(self.off)
    }
}

/// Simple scoped-thread `Fork` for correctness tests.
struct ScopedFork(usize);
impl Fork for ScopedFork {
    fn width(&self) -> usize {
        self.0
    }
    fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        if self.0 == 1 {
            f(0);
            return;
        }
        std::thread::scope(|s| {
            for p in 1..self.0 {
                s.spawn(move || f(p));
            }
            f(0);
        });
    }
}

/// Persistent worker-pool `Fork` with pre-spawned fresh threads so the allocation-count test
/// counts ONLY allocations made inside `gemm_team` (never `std::thread::spawn`).
struct PersistentPoolFork {
    width: usize,
    start: Arc<Barrier>,
    end: Arc<Barrier>,
    task: Arc<Mutex<Option<usize>>>, // stores `&(dyn Fn(usize) + Sync)` erased via transmute
    count_allocs: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl PersistentPoolFork {
    fn new(width: usize) -> Self {
        assert!(width >= 1);
        let start = Arc::new(Barrier::new(width));
        let end = Arc::new(Barrier::new(width));
        let task: Arc<Mutex<Option<usize>>> = Arc::new(Mutex::new(None));
        let count_allocs = Arc::new(AtomicBool::new(false));
        let shutdown = Arc::new(AtomicBool::new(false));
        let mut handles = Vec::with_capacity(width - 1);
        for p in 1..width {
            let start = Arc::clone(&start);
            let end = Arc::clone(&end);
            let task = Arc::clone(&task);
            let count_allocs = Arc::clone(&count_allocs);
            let shutdown = Arc::clone(&shutdown);
            handles.push(std::thread::spawn(move || loop {
                start.wait();
                if shutdown.load(Ordering::Acquire) {
                    return;
                }
                let f_ptr = task.lock().unwrap().unwrap() as *const &(dyn Fn(usize) + Sync);
                let counted_now = count_allocs.load(Ordering::Acquire);
                if counted_now {
                    COUNTED.with(|c| c.set(true));
                }
                unsafe { (*f_ptr)(p) };
                if counted_now {
                    COUNTED.with(|c| c.set(false));
                }
                end.wait();
            }));
        }
        Self {
            width,
            start,
            end,
            task,
            count_allocs,
            shutdown,
            handles,
        }
    }

    fn set_counting(&self, enabled: bool) {
        self.count_allocs.store(enabled, Ordering::Release);
    }
}

impl Fork for PersistentPoolFork {
    fn width(&self) -> usize {
        self.width
    }
    fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        if self.width == 1 {
            f(0);
            return;
        }
        let f_ref: &(dyn Fn(usize) + Sync) = f;
        let ptr_addr = (&f_ref as *const &(dyn Fn(usize) + Sync)) as usize;
        *self.task.lock().unwrap() = Some(ptr_addr);
        self.start.wait();
        f(0);
        self.end.wait();
        *self.task.lock().unwrap() = None;
    }
}

impl Drop for PersistentPoolFork {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        if self.width > 1 {
            self.start.wait();
        }
        for h in self.handles.drain(..) {
            h.join().unwrap();
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Call {
    m: usize,
    n: usize,
    k: usize,
    dst: Layout2,
    lhs: Layout2,
    rhs: Layout2,
    read_dst: bool,
    conj: (bool, bool, bool),
}

fn run_serial_with_stack<T: Scalar>(call: Call, seed: u64) -> Vec<T> {
    let mut rng = Rng(seed);
    let mut dst = Mat::<T>::new(&mut rng, call.m, call.n, call.dst);
    let lhs = Mat::<T>::new(&mut rng, call.m, call.k, call.lhs);
    let rhs = Mat::<T>::new(&mut rng, call.k, call.n, call.rhs);
    let (alpha, beta) = (T::sample(&mut rng), T::sample(&mut rng));
    let (cd, cl, cr) = if T::COMPLEX {
        call.conj
    } else {
        (false, false, false)
    };
    let req = gemm_scratch::<T>(call.m, call.n, call.k, Parallelism::None);
    let mut buf = MemBuffer::new(req);
    unsafe {
        gemm_with_stack(
            call.m,
            call.n,
            call.k,
            dst.ptr_mut(),
            dst.cs,
            dst.rs,
            call.read_dst,
            lhs.ptr(),
            lhs.cs,
            lhs.rs,
            rhs.ptr(),
            rhs.cs,
            rhs.rs,
            alpha,
            beta,
            cd,
            cl,
            cr,
            Parallelism::None,
            MemStack::new(&mut buf),
        );
    }
    dst.buf
}

fn run_team<T: Scalar>(
    call: Call,
    seed: u64,
    fork: &dyn Fork,
    domains: &[DomainSlot],
    num_domains: usize,
    unaligned_offset: usize,
) -> Vec<T> {
    let mut rng = Rng(seed);
    let mut dst = Mat::<T>::new(&mut rng, call.m, call.n, call.dst);
    let lhs = Mat::<T>::new(&mut rng, call.m, call.k, call.lhs);
    let rhs = Mat::<T>::new(&mut rng, call.k, call.n, call.rhs);
    let (alpha, beta) = (T::sample(&mut rng), T::sample(&mut rng));
    let (cd, cl, cr) = if T::COMPLEX {
        call.conj
    } else {
        (false, false, false)
    };
    let max_domain_width = domains.iter().map(|s| s.width).max().unwrap_or(1);
    let req = gemm_team_scratch::<T>(call.m, call.n, call.k, max_domain_width);

    // Surround every buffer with canary bytes and poison its interior with 0xA5 to ensure
    // uninitialised memory is handled cleanly and writes stay strictly within the queried size.
    const GUARD: usize = 64;
    const CANARY: u8 = 0x5A;
    let d_bytes = req.per_domain.size_bytes();
    let m_bytes = req.per_member.size_bytes();

    let mut domain_vecs: Vec<Vec<u8>> = (0..num_domains)
        .map(|_| {
            let mut v = vec![0xA5u8; GUARD + unaligned_offset + d_bytes + GUARD];
            v[..GUARD + unaligned_offset].fill(CANARY);
            v[GUARD + unaligned_offset + d_bytes..].fill(CANARY);
            v
        })
        .collect();
    let mut member_vecs: Vec<Vec<u8>> = (0..fork.width())
        .map(|_| {
            let mut v = vec![0xA5u8; GUARD + unaligned_offset + m_bytes + GUARD];
            v[..GUARD + unaligned_offset].fill(CANARY);
            v[GUARD + unaligned_offset + m_bytes..].fill(CANARY);
            v
        })
        .collect();

    let per_domain_ptrs: Vec<*mut u8> = domain_vecs
        .iter_mut()
        .map(|v| unsafe { v.as_mut_ptr().add(GUARD + unaligned_offset) })
        .collect();
    let member_addrs: Vec<usize> = member_vecs
        .iter_mut()
        .map(|v| unsafe { v.as_mut_ptr().add(GUARD + unaligned_offset) as usize })
        .collect();

    unsafe {
        gemm_team(
            call.m,
            call.n,
            call.k,
            dst.ptr_mut(),
            dst.cs,
            dst.rs,
            call.read_dst,
            lhs.ptr(),
            lhs.cs,
            lhs.rs,
            rhs.ptr(),
            rhs.cs,
            rhs.rs,
            alpha,
            beta,
            cd,
            cl,
            cr,
            fork,
            domains,
            &per_domain_ptrs,
            |p| member_addrs[p] as *mut u8,
        );
    }

    for (d, v) in domain_vecs.iter().enumerate() {
        assert!(
            v[..GUARD + unaligned_offset].iter().all(|&b| b == CANARY),
            "domain {d} leading guard corrupted"
        );
        assert!(
            v[GUARD + unaligned_offset + d_bytes..]
                .iter()
                .all(|&b| b == CANARY),
            "domain {d} trailing guard corrupted"
        );
    }
    for (p, v) in member_vecs.iter().enumerate() {
        assert!(
            v[..GUARD + unaligned_offset].iter().all(|&b| b == CANARY),
            "member {p} leading guard corrupted"
        );
        assert!(
            v[GUARD + unaligned_offset + m_bytes..]
                .iter()
                .all(|&b| b == CANARY),
            "member {p} trailing guard corrupted"
        );
    }

    dst.buf
}

fn check_bit_identical<T: Scalar>(seed_base: u64) {
    let shapes: &[(usize, usize, usize)] = &[
        (0, 5, 7),
        (5, 0, 7),
        (5, 7, 0),
        (3, 4, 2),
        (1, 64, 50),
        (64, 1, 50),
        (16, 16, 64),
        (40, 40, 600),
        (64, 128, 64),
        (129, 131, 300),
        (200, 180, 150),
    ];

    let topologies: &[(&str, usize, &[DomainSlot])] = &[
        (
            "1dom_1thr",
            1,
            &[DomainSlot {
                domain: 0,
                rank: 0,
                width: 1,
            }],
        ),
        (
            "1dom_4thr",
            1,
            &[
                DomainSlot {
                    domain: 0,
                    rank: 0,
                    width: 4,
                },
                DomainSlot {
                    domain: 0,
                    rank: 1,
                    width: 4,
                },
                DomainSlot {
                    domain: 0,
                    rank: 2,
                    width: 4,
                },
                DomainSlot {
                    domain: 0,
                    rank: 3,
                    width: 4,
                },
            ],
        ),
        (
            "2dom_close_2+2",
            2,
            &[
                DomainSlot {
                    domain: 0,
                    rank: 0,
                    width: 2,
                },
                DomainSlot {
                    domain: 0,
                    rank: 1,
                    width: 2,
                },
                DomainSlot {
                    domain: 1,
                    rank: 0,
                    width: 2,
                },
                DomainSlot {
                    domain: 1,
                    rank: 1,
                    width: 2,
                },
            ],
        ),
        // Non-contiguous Spread placement (D6): members of each domain are interleaved.
        (
            "2dom_spread_2+2",
            2,
            &[
                DomainSlot {
                    domain: 0,
                    rank: 0,
                    width: 2,
                },
                DomainSlot {
                    domain: 1,
                    rank: 0,
                    width: 2,
                },
                DomainSlot {
                    domain: 0,
                    rank: 1,
                    width: 2,
                },
                DomainSlot {
                    domain: 1,
                    rank: 1,
                    width: 2,
                },
            ],
        ),
        // Unequal domain widths (1 + 3) in non-contiguous order.
        (
            "2dom_unequal_1+3",
            2,
            &[
                DomainSlot {
                    domain: 1,
                    rank: 0,
                    width: 3,
                },
                DomainSlot {
                    domain: 0,
                    rank: 0,
                    width: 1,
                },
                DomainSlot {
                    domain: 1,
                    rank: 1,
                    width: 3,
                },
                DomainSlot {
                    domain: 1,
                    rank: 2,
                    width: 3,
                },
            ],
        ),
        // Three domains (2 + 1 + 2).
        (
            "3dom_2+1+2",
            3,
            &[
                DomainSlot {
                    domain: 0,
                    rank: 0,
                    width: 2,
                },
                DomainSlot {
                    domain: 1,
                    rank: 0,
                    width: 1,
                },
                DomainSlot {
                    domain: 2,
                    rank: 0,
                    width: 2,
                },
                DomainSlot {
                    domain: 0,
                    rank: 1,
                    width: 2,
                },
                DomainSlot {
                    domain: 2,
                    rank: 1,
                    width: 2,
                },
            ],
        ),
    ];

    let mut rng = Rng(seed_base);
    let mut calls = Vec::new();
    for &(m, n, k) in shapes {
        calls.push(Call {
            m,
            n,
            k,
            dst: Layout2::PLAIN,
            lhs: Layout2::PLAIN,
            rhs: Layout2::PLAIN,
            read_dst: true,
            conj: (false, false, false),
        });
        calls.push(Call {
            m,
            n,
            k,
            dst: Layout2::sample(&mut rng),
            lhs: Layout2::sample(&mut rng),
            rhs: Layout2::sample(&mut rng),
            read_dst: rng.below(2) == 0,
            conj: (rng.below(2) == 0, rng.below(2) == 0, rng.below(2) == 0),
        });
    }

    for (idx, &call) in calls.iter().enumerate() {
        let seed = seed_base * 1000 + idx as u64;
        let want = run_serial_with_stack::<T>(call, seed);
        for &(name, num_domains, domains) in topologies {
            let fork = ScopedFork(domains.len());
            // Alternate aligned (0) and intentionally unaligned (+1) base offsets to check both.
            let off = idx % 2;
            let got = run_team::<T>(call, seed, &fork, domains, num_domains, off);
            assert!(
                want.iter().zip(&got).all(|(a, b)| a.bits() == b.bits()),
                "mismatch for {} topo={name} call={call:?}",
                core::any::type_name::<T>()
            );
        }
    }
}

#[test]
fn team_gemm_is_bit_identical_to_serial_with_stack() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    check_bit_identical::<f64>(1);
    check_bit_identical::<f32>(2);
    check_bit_identical::<c64>(3);
    check_bit_identical::<c32>(4);
}

#[test]
fn team_gemm_more_participants_than_tiles_across_multiple_kc_blocks() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let call = Call {
        m: 16,
        n: 16,
        k: 4096,
        dst: Layout2::PLAIN,
        lhs: Layout2 {
            row_major: true,
            ..Layout2::PLAIN
        },
        rhs: Layout2 {
            row_major: false,
            ..Layout2::PLAIN
        },
        read_dst: true,
        conj: (false, false, false),
    };
    let want = run_serial_with_stack::<f64>(call, 999);
    let domains: Vec<DomainSlot> = (0..8)
        .map(|rank| DomainSlot {
            domain: 0,
            rank,
            width: 8,
        })
        .collect();
    let fork = ScopedFork(8);
    let got = run_team::<f64>(call, 999, &fork, &domains, 1, 0);
    assert!(want.iter().zip(&got).all(|(a, b)| a.bits() == b.bits()));
}

#[test]
fn team_scratch_query_is_shape_and_domain_width_dependent() {
    assert_eq!(gemm_team_scratch::<f64>(0, 64, 64, 4), TeamScratch::EMPTY);
    assert_eq!(gemm_team_scratch::<f64>(64, 0, 64, 4), TeamScratch::EMPTY);
    assert_eq!(gemm_team_scratch::<f64>(64, 64, 0, 4), TeamScratch::EMPTY);

    let small = gemm_team_scratch::<f64>(16, 16, 16, 1);
    let medium = gemm_team_scratch::<f64>(64, 64, 64, 1);
    let large = gemm_team_scratch::<f64>(512, 512, 512, 1);
    assert!(small.per_domain.size_bytes() > 0);
    assert!(small.per_member.size_bytes() > 0);
    assert!(small.per_domain.size_bytes() < medium.per_domain.size_bytes());
    assert!(medium.per_domain.size_bytes() < large.per_domain.size_bytes());
    assert!(small.per_member.size_bytes() < medium.per_member.size_bytes());

    let w1 = gemm_team_scratch::<f64>(128, 128, 128, 1);
    let w4 = gemm_team_scratch::<f64>(128, 128, 128, 4);
    assert!(
        w4.per_domain.size_bytes() > w1.per_domain.size_bytes(),
        "max_domain_width > 1 must reserve in-domain barrier flag space in per_domain"
    );
    assert_eq!(w4.per_member, w1.per_member);
}

/// Recording test fork that executes domain 0's participants to completion while verifying
/// domain 1's panel buffer is untouched, then executes domain 1's participants while verifying
/// domain 0's panel buffer is unchanged. Also checks that the leader never touched either panel
/// before `fork.run`, and that `member_storage(p)` is only ever called inside `fork.run` by
/// participant `p`.
struct TwoDomainRecordingFork<'a> {
    domains: &'a [DomainSlot],
    domain0_buf: *const u8,
    domain1_buf: *const u8,
    domain_len: usize,
    poison: u8,
    in_run: &'a AtomicBool,
    current_domain: &'a AtomicUsize,
}

unsafe impl Sync for TwoDomainRecordingFork<'_> {}

impl Fork for TwoDomainRecordingFork<'_> {
    fn width(&self) -> usize {
        self.domains.len()
    }

    fn run(&self, f: &(dyn Fn(usize) + Sync)) {
        let d0 = unsafe { std::slice::from_raw_parts(self.domain0_buf, self.domain_len) };
        let d1 = unsafe { std::slice::from_raw_parts(self.domain1_buf, self.domain_len) };

        // Before any participant runs, neither domain panel may have been written by the leader.
        assert!(
            d0.iter().all(|&b| b == self.poison),
            "leader wrote domain 0 panel before fork.run"
        );
        assert!(
            d1.iter().all(|&b| b == self.poison),
            "leader wrote domain 1 panel before fork.run"
        );

        let d0_members: Vec<usize> = self
            .domains
            .iter()
            .enumerate()
            .filter_map(|(p, s)| (s.domain == 0).then_some(p))
            .collect();
        let d1_members: Vec<usize> = self
            .domains
            .iter()
            .enumerate()
            .filter_map(|(p, s)| (s.domain == 1).then_some(p))
            .collect();

        self.in_run.store(true, Ordering::Release);

        // Phase 1: run ONLY domain 0's members concurrently.
        self.current_domain.store(0, Ordering::Release);
        std::thread::scope(|s| {
            for &p in &d0_members {
                s.spawn(move || f(p));
            }
        });
        assert!(
            d0.iter().any(|&b| b != self.poison),
            "domain 0 members should have written domain 0's panel"
        );
        assert!(
            d1.iter().all(|&b| b == self.poison),
            "domain 0 members must NEVER write domain 1's panel"
        );
        let d0_snapshot = d0.to_vec();

        // Phase 2: run ONLY domain 1's members concurrently.
        self.current_domain.store(1, Ordering::Release);
        std::thread::scope(|s| {
            for &p in &d1_members {
                s.spawn(move || f(p));
            }
        });
        assert!(
            d1.iter().any(|&b| b != self.poison),
            "domain 1 members should have written domain 1's panel"
        );
        assert_eq!(
            d0,
            d0_snapshot.as_slice(),
            "domain 1 members must NEVER write domain 0's panel"
        );

        self.in_run.store(false, Ordering::Release);
    }
}

#[test]
fn two_domains_write_only_their_own_panel_and_member_storage() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    // Large enough to force RHS packing (`m > 2 * MR` with non-unit `rhs_rs`) AND LHS packing
    // (`lhs` row-major), with enough columns that both domains receive columns.
    let call = Call {
        m: 128,
        n: 128,
        k: 128,
        dst: Layout2::PLAIN,
        lhs: Layout2 {
            row_major: true,
            ..Layout2::PLAIN
        },
        rhs: Layout2 {
            row_major: true,
            ..Layout2::PLAIN
        },
        read_dst: false,
        conj: (false, false, false),
    };
    let want = run_serial_with_stack::<f64>(call, 4242);

    // Test both contiguous (Close) and interleaved (Spread, D6) domain assignments.
    let maps: &[&[DomainSlot]] = &[
        &[
            DomainSlot {
                domain: 0,
                rank: 0,
                width: 2,
            },
            DomainSlot {
                domain: 0,
                rank: 1,
                width: 2,
            },
            DomainSlot {
                domain: 1,
                rank: 0,
                width: 2,
            },
            DomainSlot {
                domain: 1,
                rank: 1,
                width: 2,
            },
        ],
        &[
            DomainSlot {
                domain: 0,
                rank: 0,
                width: 2,
            },
            DomainSlot {
                domain: 1,
                rank: 0,
                width: 2,
            },
            DomainSlot {
                domain: 0,
                rank: 1,
                width: 2,
            },
            DomainSlot {
                domain: 1,
                rank: 1,
                width: 2,
            },
        ],
    ];

    for &domains in maps {
        let mut rng = Rng(4242);
        let mut dst = Mat::<f64>::new(&mut rng, call.m, call.n, call.dst);
        let lhs = Mat::<f64>::new(&mut rng, call.m, call.k, call.lhs);
        let rhs = Mat::<f64>::new(&mut rng, call.k, call.n, call.rhs);
        let (alpha, beta) = (f64::sample(&mut rng), f64::sample(&mut rng));

        let req = gemm_team_scratch::<f64>(call.m, call.n, call.k, 2);
        let d_len = req.per_domain.size_bytes();
        let m_len = req.per_member.size_bytes();
        let poison = 0xA5u8;

        let mut d0_buf = vec![poison; d_len];
        let mut d1_buf = vec![poison; d_len];
        let mut member_bufs: Vec<Vec<u8>> = (0..4).map(|_| vec![poison; m_len]).collect();
        let member_addrs: Vec<usize> = member_bufs
            .iter_mut()
            .map(|v| v.as_mut_ptr() as usize)
            .collect();
        let member_called: Vec<AtomicUsize> = (0..4).map(|_| AtomicUsize::new(0)).collect();
        let in_run = AtomicBool::new(false);
        let current_domain = AtomicUsize::new(usize::MAX);

        let fork = TwoDomainRecordingFork {
            domains,
            domain0_buf: d0_buf.as_ptr(),
            domain1_buf: d1_buf.as_ptr(),
            domain_len: d_len,
            poison,
            in_run: &in_run,
            current_domain: &current_domain,
        };
        let per_domain = [d0_buf.as_mut_ptr(), d1_buf.as_mut_ptr()];

        unsafe {
            gemm_team(
                call.m,
                call.n,
                call.k,
                dst.ptr_mut(),
                dst.cs,
                dst.rs,
                call.read_dst,
                lhs.ptr(),
                lhs.cs,
                lhs.rs,
                rhs.ptr(),
                rhs.cs,
                rhs.rs,
                alpha,
                beta,
                false,
                false,
                false,
                &fork,
                domains,
                &per_domain,
                |p| {
                    assert!(
                        in_run.load(Ordering::Acquire),
                        "member_storage({p}) called outside fork.run"
                    );
                    assert_eq!(
                        domains[p].domain,
                        current_domain.load(Ordering::Acquire),
                        "member_storage({p}) called while another domain was running"
                    );
                    member_called[p].fetch_add(1, Ordering::Relaxed);
                    member_addrs[p] as *mut u8
                },
            );
        }

        for p in 0..4 {
            assert_eq!(
                member_called[p].load(Ordering::Relaxed),
                1,
                "participant {p} should request its own member_storage once"
            );
            assert!(
                member_bufs[p].iter().any(|&b| b != poison),
                "participant {p} should have written its own member buffer"
            );
        }
        assert!(
            want.iter().zip(&dst.buf).all(|(a, b)| a.bits() == b.bits()),
            "two-domain recording fork result must match serial bit-for-bit"
        );
    }
}

fn warm_up_process() {
    let call = Call {
        m: 64,
        n: 64,
        k: 64,
        dst: Layout2::PLAIN,
        lhs: Layout2::PLAIN,
        rhs: Layout2::PLAIN,
        read_dst: false,
        conj: (false, false, false),
    };
    let domains = [DomainSlot {
        domain: 0,
        rank: 0,
        width: 1,
    }];
    let fork = ScopedFork(1);
    let _ = run_team::<f64>(call, 1, &fork, &domains, 1, 0);
    let _ = run_team::<f32>(call, 1, &fork, &domains, 1, 0);
    let _ = run_team::<c64>(call, 1, &fork, &domains, 1, 0);
    let _ = run_team::<c32>(call, 1, &fork, &domains, 1, 0);
}

fn check_zero_alloc_first_call<T: Scalar>(domains: &[DomainSlot], num_domains: usize) {
    let shapes = [(64, 64, 64), (128, 128, 128), (32, 1024, 512)];
    let max_domain_width = domains.iter().map(|s| s.width).max().unwrap_or(1);

    // Fresh worker pool per check: none of its threads have ever run GEMM before, so any touch
    // to `L2_SLAB` or `PACK_BUF` would immediately allocate and fail this assertion.
    let pool = PersistentPoolFork::new(domains.len());
    // One uncounted no-op round first. On Apple targets `std`'s pthread-backed `Mutex` and
    // `Condvar` (inside `Barrier`) box their pthread object on first use, so the pool's own
    // first `run` allocates on whichever thread gets there first. The no-op touches neither
    // `L2_SLAB` nor `PACK_BUF`, so the worker threads stay fresh for GEMM.
    pool.run(&|_| {});

    for &(m, n, k) in &shapes {
        let mut rng = Rng(77);
        let lhs_layout = Layout2 {
            row_major: true,
            ..Layout2::PLAIN
        };
        let rhs_layout = Layout2 {
            row_major: true,
            ..Layout2::PLAIN
        };
        let mut dst = Mat::<T>::new(&mut rng, m, n, Layout2::PLAIN);
        let lhs = Mat::<T>::new(&mut rng, m, k, lhs_layout);
        let rhs = Mat::<T>::new(&mut rng, k, n, rhs_layout);
        let (alpha, beta) = (T::sample(&mut rng), T::sample(&mut rng));

        let req = gemm_team_scratch::<T>(m, n, k, max_domain_width);
        let mut domain_bufs: Vec<MemBuffer> = (0..num_domains)
            .map(|_| MemBuffer::new(req.per_domain))
            .collect();
        let mut member_bufs: Vec<MemBuffer> = (0..domains.len())
            .map(|_| MemBuffer::new(req.per_member))
            .collect();
        let per_domain: Vec<*mut u8> = domain_bufs
            .iter_mut()
            .map(|b| b.as_mut_ptr() as *mut u8)
            .collect();
        let member_addrs: Vec<usize> = member_bufs
            .iter_mut()
            .map(|b| b.as_mut_ptr() as usize)
            .collect();

        // Count on a fresh leader thread too so the leader's `L2_SLAB`/`PACK_BUF` is never warm.
        let dst_ptr = dst.ptr_mut() as usize;
        let lhs_ptr = lhs.ptr() as usize;
        let rhs_ptr = rhs.ptr() as usize;
        let per_domain_addrs: Vec<usize> = per_domain.iter().map(|&p| p as usize).collect();

        let n_alloc = std::thread::scope(|s| {
            s.spawn(|| {
                let per_domain_local: Vec<*mut u8> =
                    per_domain_addrs.iter().map(|&a| a as *mut u8).collect();
                let before = ALLOCS.load(Ordering::Relaxed);
                pool.set_counting(true);
                COUNTED.with(|c| c.set(true));
                unsafe {
                    gemm_team(
                        m,
                        n,
                        k,
                        dst_ptr as *mut T,
                        dst.cs,
                        dst.rs,
                        true,
                        lhs_ptr as *const T,
                        lhs.cs,
                        lhs.rs,
                        rhs_ptr as *const T,
                        rhs.cs,
                        rhs.rs,
                        alpha,
                        beta,
                        false,
                        false,
                        false,
                        &pool,
                        domains,
                        &per_domain_local,
                        |p| member_addrs[p] as *mut u8,
                    );
                }
                let n_alloc = ALLOCS.load(Ordering::Relaxed) - before;
                // Positive control: a known allocation in the counted region must be observed.
                drop(std::hint::black_box(Box::new(0u64)));
                let with_control = ALLOCS.load(Ordering::Relaxed) - before;
                COUNTED.with(|c| c.set(false));
                pool.set_counting(false);
                assert_eq!(
                    with_control,
                    n_alloc + 1,
                    "counting allocator missed positive control"
                );
                n_alloc
            })
            .join()
            .unwrap()
        });
        assert_eq!(
            n_alloc,
            0,
            "{} {m}x{n}x{k} ({num_domains} domains, {} threads) allocated {n_alloc} times",
            core::any::type_name::<T>(),
            domains.len()
        );
    }
}

#[test]
fn team_gemm_allocates_nothing_and_touches_no_thread_locals() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    warm_up_process();

    let one_dom_one = [DomainSlot {
        domain: 0,
        rank: 0,
        width: 1,
    }];
    let two_dom_four = [
        DomainSlot {
            domain: 0,
            rank: 0,
            width: 2,
        },
        DomainSlot {
            domain: 1,
            rank: 0,
            width: 2,
        },
        DomainSlot {
            domain: 0,
            rank: 1,
            width: 2,
        },
        DomainSlot {
            domain: 1,
            rank: 1,
            width: 2,
        },
    ];

    for (domains, num_domains) in [(&one_dom_one[..], 1), (&two_dom_four[..], 2)] {
        check_zero_alloc_first_call::<f64>(domains, num_domains);
        check_zero_alloc_first_call::<f32>(domains, num_domains);
        check_zero_alloc_first_call::<c64>(domains, num_domains);
        check_zero_alloc_first_call::<c32>(domains, num_domains);
    }
}
