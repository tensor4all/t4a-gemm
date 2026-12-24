//! Tests for `gemm_team_scratch_bound`: a monotone, symmetric, cache-capped upper bound on
//! `gemm_team_scratch` for both `per_domain` and `per_member`.

use gemm::dyn_stack::{MemBuffer, MemStack, StackReq};
use gemm::{
    c32, c64, gemm_scratch, gemm_team, gemm_team_scratch, gemm_team_scratch_bound, gemm_with_stack,
    DomainSlot, Fork, Parallelism, TeamScratch,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn range_inclusive(&mut self, lo: usize, hi: usize) -> usize {
        if lo >= hi {
            return lo;
        }
        lo + (self.next() % ((hi - lo + 1) as u64)) as usize
    }
    fn log_dim(&mut self, max: usize) -> usize {
        let bits = (usize::BITS - max.leading_zeros()).max(1);
        let shift = (self.next() as u32) % bits;
        let hi = (1usize << shift).min(max);
        self.range_inclusive(1, hi)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

fn req_holds(big: StackReq, small: StackReq) -> bool {
    big.align_bytes() != 0
        && big.size_bytes() >= small.size_bytes()
        && big.align_bytes() >= small.align_bytes()
}

fn team_holds(big: TeamScratch, small: TeamScratch) -> bool {
    req_holds(big.per_domain, small.per_domain) && req_holds(big.per_member, small.per_member)
}

fn team_or(a: TeamScratch, b: TeamScratch) -> TeamScratch {
    TeamScratch {
        per_domain: a.per_domain.or(b.per_domain),
        per_member: a.per_member.or(b.per_member),
    }
}

/// Team configurations: 1, 2, 4, and 8 participants in 1 and 2 domains.
/// Returns `(label, num_domains, domains)`.
fn team_topologies() -> Vec<(&'static str, usize, Vec<DomainSlot>)> {
    let one_domain = |p: usize| -> Vec<DomainSlot> {
        (0..p)
            .map(|rank| DomainSlot {
                domain: 0,
                rank,
                width: p,
            })
            .collect()
    };
    let two_domains_even = |p: usize| -> Vec<DomainSlot> {
        let half = p / 2;
        (0..p)
            .map(|i| DomainSlot {
                domain: i / half,
                rank: i % half,
                width: half,
            })
            .collect()
    };
    vec![
        ("1p_1d", 1, one_domain(1)),
        // 1 participant with 2 domain buffers allocated (only domain 0 occupied).
        ("1p_2d", 2, one_domain(1)),
        ("2p_1d", 1, one_domain(2)),
        ("2p_2d", 2, two_domains_even(2)),
        ("4p_1d", 1, one_domain(4)),
        ("4p_2d", 2, two_domains_even(4)),
        ("8p_1d", 1, one_domain(8)),
        ("8p_2d", 2, two_domains_even(8)),
    ]
}

fn max_width(domains: &[DomainSlot]) -> usize {
    domains.iter().map(|s| s.width).max().unwrap_or(1)
}

/// Distinct `max_domain_width` values spanning 1, 2, 4, 8 participants in 1 and 2 domains,
/// plus `0` (edge case).
const WIDTHS: &[usize] = &[0, 1, 2, 4, 8];

/// Exhaustive check over every `(m, n, k)` in `0..=66`:
/// uses a 3D prefix maximum to verify that `bound(m, n, k, w)` covers EVERY `(m', n', k')` with
/// `m' <= m`, `n' <= n`, `k' <= k`, is monotone in `m`, `n`, `k`, and `w`, and is symmetric in
/// `m` and `n`. The range `0..=66` crosses the `m, n = 64` small-size branch boundary and
/// multiples of every register block `MR` and `NR`.
fn check_exhaustive_small<T: 'static>() {
    const MAX: usize = 66;
    const STRIDE: usize = MAX + 1;
    let name = core::any::type_name::<T>();

    let mut prev_bound: Option<Vec<TeamScratch>> = None;

    for &w in WIDTHS {
        let cap = gemm_team_scratch_bound::<T>(usize::MAX, usize::MAX, usize::MAX, w);
        assert!(
            cap.per_domain.align_bytes() != 0,
            "{name}: per_domain cap overflowed"
        );
        assert!(
            cap.per_member.align_bytes() != 0,
            "{name}: per_member cap overflowed"
        );

        let mut prefix = vec![TeamScratch::EMPTY; STRIDE * STRIDE * STRIDE];
        let mut bounds = vec![TeamScratch::EMPTY; STRIDE * STRIDE * STRIDE];
        let idx = |m: usize, n: usize, k: usize| (m * STRIDE + n) * STRIDE + k;

        for m in 0..=MAX {
            for n in 0..=MAX {
                for k in 0..=MAX {
                    let exact = gemm_team_scratch::<T>(m, n, k, w);
                    let bound = gemm_team_scratch_bound::<T>(m, n, k, w);
                    let i = idx(m, n, k);
                    bounds[i] = bound;

                    let mut p = exact;
                    if m > 0 {
                        p = team_or(p, prefix[idx(m - 1, n, k)]);
                        assert!(
                            team_holds(bound, bounds[idx(m - 1, n, k)]),
                            "{name} w={w}: bound fell in m at ({m}, {n}, {k})"
                        );
                    }
                    if n > 0 {
                        p = team_or(p, prefix[idx(m, n - 1, k)]);
                        assert!(
                            team_holds(bound, bounds[idx(m, n - 1, k)]),
                            "{name} w={w}: bound fell in n at ({m}, {n}, {k})"
                        );
                    }
                    if k > 0 {
                        p = team_or(p, prefix[idx(m, n, k - 1)]);
                        assert!(
                            team_holds(bound, bounds[idx(m, n, k - 1)]),
                            "{name} w={w}: bound fell in k at ({m}, {n}, {k})"
                        );
                    }
                    prefix[i] = p;

                    assert!(
                        team_holds(bound, p),
                        "{name} w={w}: bound {bound:?} < sup_exact {p:?} at ({m}, {n}, {k})"
                    );
                    assert!(
                        team_holds(cap, bound),
                        "{name} w={w}: bound {bound:?} > cap {cap:?} at ({m}, {n}, {k})"
                    );
                    if m == 0 || n == 0 || k == 0 {
                        assert_eq!(
                            bound,
                            TeamScratch::EMPTY,
                            "{name} w={w}: non-empty at zero dim ({m}, {n}, {k})"
                        );
                    }
                    if n <= m {
                        assert_eq!(
                            bound,
                            bounds[idx(n, m, k)],
                            "{name} w={w}: not symmetric at ({m}, {n}, {k})"
                        );
                    }
                    if let Some(ref prev) = prev_bound {
                        assert!(
                            team_holds(bound, prev[i]),
                            "{name}: bound fell as width rose to {w} at ({m}, {n}, {k})"
                        );
                    }
                }
            }
        }
        prev_bound = Some(bounds);
    }
}

/// `(MR, NR)` of a real kernel module; `$lanes` is the `N` that `gemm_def!` gives it.
macro_rules! real {
    ($($path:ident)::+, $lanes:expr) => {{
        use $($path)::+ as k;
        (k::MR_DIV_N * $lanes, k::NR)
    }};
}

/// `(MR, NR)` of a complex kernel module of `__inject_mod_cplx!`.
macro_rules! cplx {
    ($($path:ident)::+, $lanes:expr) => {{
        use $($path)::+ as k;
        (k::CPLX_MR_DIV_N * $lanes, k::CPLX_NR)
    }};
}

/// The register blockings of the kernels compiled for this target and `T`, read from the kernel
/// modules' constants.
fn register_blockings<T: 'static>() -> Vec<(usize, usize)> {
    let tid = core::any::TypeId::of::<T>();
    let mut out = Vec::new();
    if tid == core::any::TypeId::of::<f64>() {
        out.push(real!(gemm_f64::microkernel::scalar::f64, 1));
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        out.push(real!(gemm_f64::microkernel::fma::f64, 4));
        #[cfg(all(feature = "x86-v4", any(target_arch = "x86", target_arch = "x86_64")))]
        out.push(real!(gemm_f64::microkernel::avx512f::f64, 8));
        #[cfg(target_arch = "aarch64")]
        out.push(real!(gemm_f64::microkernel::neon::f64, 2));
        #[cfg(all(
            target_arch = "aarch64",
            target_vendor = "apple",
            feature = "apple-sme"
        ))]
        out.push(real!(gemm_f64::microkernel::sme::f64, 8));
        #[cfg(all(target_arch = "aarch64", feature = "experimental-apple-amx"))]
        out.push(real!(gemm_f64::microkernel::amx::f64, 8));
        #[cfg(target_arch = "wasm32")]
        out.push(real!(gemm_f64::microkernel::simd128::f64, 2));
    } else if tid == core::any::TypeId::of::<f32>() {
        out.push(real!(gemm_f32::microkernel::scalar::f32, 1));
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        out.push(real!(gemm_f32::microkernel::fma::f32, 8));
        #[cfg(all(feature = "x86-v4", any(target_arch = "x86", target_arch = "x86_64")))]
        out.push(real!(gemm_f32::microkernel::avx512f::f32, 16));
        #[cfg(target_arch = "aarch64")]
        out.push(real!(gemm_f32::microkernel::neon::f32, 4));
        #[cfg(all(
            target_arch = "aarch64",
            target_vendor = "apple",
            feature = "apple-sme"
        ))]
        out.push(real!(gemm_f32::microkernel::sme::f32, 16));
        #[cfg(all(target_arch = "aarch64", feature = "experimental-apple-amx"))]
        out.push(real!(gemm_f32::microkernel::amx::f32, 16));
        #[cfg(target_arch = "wasm32")]
        out.push(real!(gemm_f32::microkernel::simd128::f32, 4));
    } else if tid == core::any::TypeId::of::<c64>() {
        out.push(cplx!(gemm_c64::microkernel::scalar::f64, 1));
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        out.push(cplx!(gemm_c64::microkernel::fma::f64, 2));
        #[cfg(all(feature = "x86-v4", any(target_arch = "x86", target_arch = "x86_64")))]
        out.push(cplx!(gemm_c64::microkernel::avx512f::f64, 4));
        #[cfg(target_arch = "aarch64")]
        out.push(real!(gemm_c64::microkernel::neonfcma::c64, 1));
        #[cfg(all(
            target_arch = "aarch64",
            target_vendor = "apple",
            feature = "apple-sme"
        ))]
        out.push(real!(gemm_c64::microkernel::sme::c64, 4));
    } else {
        out.push(cplx!(gemm_c32::microkernel::scalar::f32, 1));
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        out.push(cplx!(gemm_c32::microkernel::fma::f32, 4));
        #[cfg(all(feature = "x86-v4", any(target_arch = "x86", target_arch = "x86_64")))]
        out.push(cplx!(gemm_c32::microkernel::avx512f::f32, 8));
        #[cfg(target_arch = "aarch64")]
        out.push(real!(gemm_c32::microkernel::neonfcma::c32, 2));
        #[cfg(all(
            target_arch = "aarch64",
            target_vendor = "apple",
            feature = "apple-sme"
        ))]
        out.push(real!(gemm_c32::microkernel::sme::c32, 8));
    }
    out
}

/// Blocking/chunk boundary grid: shapes just below, at, and above:
/// - `m, n = 64` (small-size branch),
/// - register block multiples (`MR`, `NR`, `8 * MR`, `128 * NR`),
/// - `kernel_kc_cap` multiples (`kc` equal-chunk splits),
/// - `auto_nc` / L3 chunk boundaries,
/// - `auto_mc` / L2 boundaries.
fn boundary_values<T: 'static>() -> (Vec<usize>, Vec<usize>) {
    let sizeof = core::mem::size_of::<T>();
    let info = *gemm_common::cache::CACHE_INFO;
    let l2 = info[1].cache_bytes;
    let l3 = info[2].cache_bytes;
    let l3_assoc = info[2].associativity.max(2);

    let mut dims: Vec<usize> = vec![
        0, 1, 2, 3, 4, 6, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 49, 63, 64, 65, 66,
        95, 96, 97, 127, 128, 129, 191, 192, 193, 255, 256, 257, 383, 384, 385, 400, 511, 512, 513,
        767, 768, 769, 1000, 1023, 1024, 1025, 2000, 2047, 2048, 2049, 4000, 4095, 4096, 4097,
        8000, 8191, 8192, 8193,
    ];
    let mut depths: Vec<usize> = vec![
        0, 1, 2, 7, 8, 63, 64, 65, 255, 256, 257, 400, 511, 512, 513, 1000, 1023, 1024, 1025, 2000,
        2047, 2048, 2049, 4000, 4095, 4096, 4097, 8000, 8191, 8192, 8193, 16385, 32769, 65537,
    ];

    for (mr, nr) in register_blockings::<T>() {
        let kc_cap = gemm_common::cache::kernel_kc_cap(mr, nr, sizeof);
        for mult in [1usize, 2] {
            let k0 = kc_cap.saturating_mul(mult);
            for d in [k0.saturating_sub(1), k0, k0.saturating_add(1)] {
                depths.push(d);
            }
        }
        // `8 * MR` and `128 * NR` bounds.
        for base in [8 * mr, 128 * nr] {
            for d in [base.saturating_sub(1), base, base.saturating_add(1)] {
                dims.push(d);
            }
        }
        // L2 `mc` boundary on the small-size branch at `kc_cap`.
        if kc_cap > 0 && l2 > 0 {
            let mc_small = (l2 / sizeof / kc_cap) / mr * mr;
            if mc_small > 0 && mc_small <= 64 {
                for d in [mc_small.saturating_sub(1), mc_small, mc_small + 1] {
                    dims.push(d);
                }
            }
        }
        // L3 `auto_nc` boundary at `kc_cap`.
        if l3 > 0 && kc_cap > 0 {
            let rhs_max = ((l3_assoc - 1) * l3) / l3_assoc;
            let nc0 = (rhs_max / (sizeof * kc_cap)) / nr * nr;
            if nc0 > 0 && nc0 <= 65536 {
                for d in [nc0.saturating_sub(1), nc0, nc0 + 1] {
                    dims.push(d);
                }
            }
        }
    }

    dims.sort_unstable();
    dims.dedup();
    depths.sort_unstable();
    depths.dedup();
    (dims, depths)
}

fn check_blocking_boundaries<T: 'static>() {
    let (dims, depths) = boundary_values::<T>();
    let name = core::any::type_name::<T>();
    let n_dims = dims.len();
    let n_depths = depths.len();

    for &w in &[1usize, 2, 4, 8] {
        let cap = gemm_team_scratch_bound::<T>(usize::MAX, usize::MAX, usize::MAX, w);
        assert!(cap.per_domain.align_bytes() != 0);
        assert!(cap.per_member.align_bytes() != 0);

        let idx = |i: usize, j: usize, l: usize| (i * n_dims + j) * n_depths + l;
        let mut prefix = vec![TeamScratch::EMPTY; n_dims * n_dims * n_depths];
        let mut bounds = vec![TeamScratch::EMPTY; n_dims * n_dims * n_depths];

        for (i, &m) in dims.iter().enumerate() {
            for (j, &n) in dims.iter().enumerate() {
                for (l, &k) in depths.iter().enumerate() {
                    let exact = gemm_team_scratch::<T>(m, n, k, w);
                    let bound = gemm_team_scratch_bound::<T>(m, n, k, w);
                    let cur = idx(i, j, l);
                    bounds[cur] = bound;

                    let mut p = exact;
                    if i > 0 {
                        p = team_or(p, prefix[idx(i - 1, j, l)]);
                        assert!(
                            team_holds(bound, bounds[idx(i - 1, j, l)]),
                            "{name} w={w}: fell in m from {} to {m} at n={n}, k={k}",
                            dims[i - 1]
                        );
                    }
                    if j > 0 {
                        p = team_or(p, prefix[idx(i, j - 1, l)]);
                        assert!(
                            team_holds(bound, bounds[idx(i, j - 1, l)]),
                            "{name} w={w}: fell in n from {} to {n} at m={m}, k={k}",
                            dims[j - 1]
                        );
                    }
                    if l > 0 {
                        p = team_or(p, prefix[idx(i, j, l - 1)]);
                        assert!(
                            team_holds(bound, bounds[idx(i, j, l - 1)]),
                            "{name} w={w}: fell in k from {} to {k} at m={m}, n={n}",
                            depths[l - 1]
                        );
                    }
                    prefix[cur] = p;

                    assert!(
                        team_holds(bound, p),
                        "{name} w={w}: bound {bound:?} < sup_exact {p:?} at ({m}, {n}, {k})"
                    );
                    assert!(
                        team_holds(cap, bound),
                        "{name} w={w}: bound {bound:?} > cap {cap:?} at ({m}, {n}, {k})"
                    );
                    if j <= i {
                        assert_eq!(
                            bound,
                            bounds[idx(j, i, l)],
                            "{name} w={w}: not symmetric at ({m}, {n}, {k})"
                        );
                    }
                }
            }
        }
    }
}

/// Random sampling over large shapes (up to 32768 in each dimension) for all scalar types and
/// team widths (1, 2, 4, 8 participants in 1 and 2 domains), checking direct domination,
/// domination of random and corner sub-shapes `(m', n', k') <= (m, n, k)`, and monotonicity.
fn check_random_large<T: 'static>(seed: u64) {
    let mut rng = Rng(seed);
    let name = core::any::type_name::<T>();

    for &w in &[1usize, 2, 4, 8] {
        let cap = gemm_team_scratch_bound::<T>(usize::MAX, usize::MAX, usize::MAX, w);
        for _ in 0..4000 {
            let m = rng.log_dim(32768);
            let n = rng.log_dim(32768);
            let k = rng.log_dim(32768);
            let b = gemm_team_scratch_bound::<T>(m, n, k, w);
            let e = gemm_team_scratch::<T>(m, n, k, w);

            assert!(
                team_holds(b, e),
                "{name} w={w}: bound {b:?} < exact {e:?} at ({m}, {n}, {k})"
            );
            assert!(
                team_holds(cap, b),
                "{name} w={w}: bound {b:?} > cap {cap:?} at ({m}, {n}, {k})"
            );
            assert_eq!(
                b,
                gemm_team_scratch_bound::<T>(n, m, k, w),
                "{name} w={w}: not symmetric at ({m}, {n}, {k})"
            );

            // Corner sub-shapes specifically probing the `<= 64 x 64` small branch.
            let corners = [
                (m.min(64), n.min(64), k),
                (m.min(64), n.min(64), k.min(512)),
                (m.min(64), n, k),
                (m, n.min(64), k),
                (1, 1, k),
            ];
            for (m1, n1, k1) in corners {
                let sub = gemm_team_scratch::<T>(m1, n1, k1, w);
                assert!(
                    team_holds(b, sub),
                    "{name} w={w}: bound({m},{n},{k})={b:?} < exact({m1},{n1},{k1})={sub:?}"
                );
            }

            // Random sub-shapes `(m', n', k') <= (m, n, k)` and `w' <= w`.
            for _ in 0..8 {
                let m1 = rng.range_inclusive(0, m);
                let n1 = rng.range_inclusive(0, n);
                let k1 = rng.range_inclusive(0, k);
                let w1 = rng.range_inclusive(0, w);
                let sub_exact = gemm_team_scratch::<T>(m1, n1, k1, w1);
                let sub_bound = gemm_team_scratch_bound::<T>(m1, n1, k1, w1);
                assert!(
                    team_holds(b, sub_exact),
                    "{name} w={w}: bound({m},{n},{k}) < exact({m1},{n1},{k1}, w={w1})"
                );
                assert!(
                    team_holds(b, sub_bound),
                    "{name} w={w}: bound({m},{n},{k}) < bound({m1},{n1},{k1}, w={w1})"
                );
            }
        }
    }
}

/// Report `bound / actual` at square sizes 400, 1000, 2000, 4000, 8000 for all scalar types and
/// team topologies (1, 2, 4, 8 participants in 1 and 2 domains). The ratio depends on the host's
/// caches and is not part of the contract, so only the lower bound is asserted.
fn report_tightness_ratios<T: 'static>() {
    let sizes = [400usize, 1000, 2000, 4000, 8000];
    let name = core::any::type_name::<T>();
    let topos = team_topologies();

    for &s in &sizes {
        for &(topo_name, _num_domains, ref domains) in &topos {
            let w = max_width(domains);
            let actual = gemm_team_scratch::<T>(s, s, s, w);
            let bound = gemm_team_scratch_bound::<T>(s, s, s, w);

            assert!(team_holds(bound, actual));

            let dom_ratio =
                bound.per_domain.size_bytes() as f64 / actual.per_domain.size_bytes() as f64;
            let mem_ratio =
                bound.per_member.size_bytes() as f64 / actual.per_member.size_bytes() as f64;

            if topo_name == "1p_1d" || topo_name == "4p_1d" {
                println!(
                    "{name:30} n={s:4} topo={topo_name:5} (w={w}) | \
                     per_domain: bound={:10} actual={:10} ratio={dom_ratio:.4} | \
                     per_member: bound={:8} actual={:8} ratio={mem_ratio:.4}",
                    bound.per_domain.size_bytes(),
                    actual.per_domain.size_bytes(),
                    bound.per_member.size_bytes(),
                    actual.per_member.size_bytes(),
                );
            }
        }
    }
}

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

trait Scalar: Copy + PartialEq + core::fmt::Debug + Send + Sync + 'static {
    fn sample(rng: &mut Rng) -> Self;
    fn bits(self) -> (u64, u64);
}
impl Scalar for f64 {
    fn sample(rng: &mut Rng) -> Self {
        rng.unit()
    }
    fn bits(self) -> (u64, u64) {
        (self.to_bits(), 0)
    }
}
impl Scalar for f32 {
    fn sample(rng: &mut Rng) -> Self {
        rng.unit() as f32
    }
    fn bits(self) -> (u64, u64) {
        (self.to_bits() as u64, 0)
    }
}
impl Scalar for c64 {
    fn sample(rng: &mut Rng) -> Self {
        c64::new(rng.unit(), rng.unit())
    }
    fn bits(self) -> (u64, u64) {
        (self.re.to_bits(), self.im.to_bits())
    }
}
impl Scalar for c32 {
    fn sample(rng: &mut Rng) -> Self {
        c32::new(rng.unit() as f32, rng.unit() as f32)
    }
    fn bits(self) -> (u64, u64) {
        (self.re.to_bits() as u64, self.im.to_bits() as u64)
    }
}

/// Reserve ONE workspace per topology sized by `gemm_team_scratch_bound(192, 128, 1024, w)` and
/// execute a sequence of smaller products (including small-branch `<= 64 x 64`, boundary
/// `64 x 65`, tall/wide, and full-size shapes) through `gemm_team`, checking guard canaries and
/// bit-for-bit equality against `gemm_with_stack`.
///
/// Every shape runs with a column-major and with a row-major RHS. The latter has a non-unit row
/// stride, so on every target the RHS is packed into `per_domain` once `m > 2 * MR`; `m = 192`
/// is above that for the widest kernel (`MR = 64`). With a unit row stride x86 would pack only
/// above `128 * MR` rows.
fn check_execution_on_bound<T: Scalar>(seed_base: u64) {
    let (m_max, n_max, k_max) = (192, 128, 1024);
    let max_mr = register_blockings::<T>()
        .iter()
        .map(|&(mr, _)| mr)
        .max()
        .unwrap();
    assert!(m_max > 2 * max_mr);
    let sub_shapes: &[(usize, usize, usize)] = &[
        (0, 64, 64),
        (64, 0, 64),
        (64, 64, 0),
        (1, 1, 1),
        (17, 23, 513),
        (64, 64, 1024),
        (64, 65, 513),
        (65, 64, 513),
        (128, 32, 600),
        (32, 128, 600),
        (128, 128, 1024),
        (192, 32, 600),
        (192, 128, 1024),
    ];

    const GUARD: usize = 64;
    const CANARY: u8 = 0x5A;

    for (topo_name, num_domains, domains) in team_topologies() {
        let w = max_width(&domains);
        let req = gemm_team_scratch_bound::<T>(m_max, n_max, k_max, w);
        let d_bytes = req.per_domain.size_bytes();
        let m_bytes = req.per_member.size_bytes();

        let mut domain_vecs: Vec<Vec<u8>> = (0..num_domains)
            .map(|_| {
                let mut v = vec![0xA5u8; GUARD + d_bytes + GUARD];
                v[..GUARD].fill(CANARY);
                v[GUARD + d_bytes..].fill(CANARY);
                v
            })
            .collect();
        let mut member_vecs: Vec<Vec<u8>> = (0..domains.len())
            .map(|_| {
                let mut v = vec![0xA5u8; GUARD + m_bytes + GUARD];
                v[..GUARD].fill(CANARY);
                v[GUARD + m_bytes..].fill(CANARY);
                v
            })
            .collect();

        let fork = ScopedFork(domains.len());

        let runs = sub_shapes
            .iter()
            .enumerate()
            .flat_map(|(idx, &shape)| [(idx, shape, false), (idx, shape, true)]);
        for (idx, (m, n, k), row_major_rhs) in runs {
            let (rhs_cs, rhs_rs) = if row_major_rhs {
                (1, n as isize)
            } else {
                (k as isize, 1)
            };
            let mut rng = Rng(seed_base * 1000 + idx as u64);
            let mut want: Vec<T> = (0..m * n).map(|_| T::sample(&mut rng)).collect();
            let mut got = want.clone();
            let lhs: Vec<T> = (0..m * k).map(|_| T::sample(&mut rng)).collect();
            let rhs: Vec<T> = (0..k * n).map(|_| T::sample(&mut rng)).collect();
            let (alpha, beta) = (T::sample(&mut rng), T::sample(&mut rng));

            let serial_req = gemm_scratch::<T>(m, n, k, Parallelism::None);
            let mut serial_buf = MemBuffer::new(serial_req);
            unsafe {
                gemm_with_stack(
                    m,
                    n,
                    k,
                    want.as_mut_ptr(),
                    m as isize,
                    1,
                    true,
                    lhs.as_ptr(),
                    m as isize,
                    1,
                    rhs.as_ptr(),
                    rhs_cs,
                    rhs_rs,
                    alpha,
                    beta,
                    false,
                    false,
                    false,
                    Parallelism::None,
                    MemStack::new(&mut serial_buf),
                );
            }

            // Re-poison interior bytes between calls while keeping guard canaries intact.
            for v in &mut domain_vecs {
                v[GUARD..GUARD + d_bytes].fill(0xA5);
            }
            for v in &mut member_vecs {
                v[GUARD..GUARD + m_bytes].fill(0xA5);
            }
            let per_domain_ptrs: Vec<*mut u8> = domain_vecs
                .iter_mut()
                .map(|v| unsafe { v.as_mut_ptr().add(GUARD) })
                .collect();
            let member_addrs: Vec<usize> = member_vecs
                .iter_mut()
                .map(|v| unsafe { v.as_mut_ptr().add(GUARD) as usize })
                .collect();

            unsafe {
                gemm_team(
                    m,
                    n,
                    k,
                    got.as_mut_ptr(),
                    m as isize,
                    1,
                    true,
                    lhs.as_ptr(),
                    m as isize,
                    1,
                    rhs.as_ptr(),
                    rhs_cs,
                    rhs_rs,
                    alpha,
                    beta,
                    false,
                    false,
                    false,
                    &fork,
                    &domains,
                    &per_domain_ptrs,
                    |p| member_addrs[p] as *mut u8,
                );
            }

            for (d, v) in domain_vecs.iter().enumerate() {
                assert!(
                    v[..GUARD].iter().all(|&b| b == CANARY),
                    "{topo_name}: domain {d} leading canary corrupted at ({m},{n},{k})"
                );
                assert!(
                    v[GUARD + d_bytes..].iter().all(|&b| b == CANARY),
                    "{topo_name}: domain {d} trailing canary corrupted at ({m},{n},{k})"
                );
            }
            // The packed RHS really went through a caller's domain buffer. Which domain owns the
            // columns depends on `NR`: a single `NR` tile leaves the other domain idle.
            if row_major_rhs && m > 2 * max_mr && n > 1 && k > 2 {
                assert!(
                    domain_vecs
                        .iter()
                        .any(|v| v[GUARD..GUARD + d_bytes].iter().any(|&b| b != 0xA5)),
                    "{topo_name}: no domain workspace was written at ({m},{n},{k})"
                );
            }
            for (p, v) in member_vecs.iter().enumerate() {
                assert!(
                    v[..GUARD].iter().all(|&b| b == CANARY),
                    "{topo_name}: member {p} leading canary corrupted at ({m},{n},{k})"
                );
                assert!(
                    v[GUARD + m_bytes..].iter().all(|&b| b == CANARY),
                    "{topo_name}: member {p} trailing canary corrupted at ({m},{n},{k})"
                );
            }
            assert!(
                want.iter().zip(&got).all(|(a, b)| a.bits() == b.bits()),
                "{} {topo_name}: result mismatch at ({m}, {n}, {k})",
                core::any::type_name::<T>()
            );
        }
    }
}

macro_rules! for_each_type {
    ($($name:ident => $f:ident;)*) => {$(
        #[test]
        fn $name() {
            $f::<f64>();
            $f::<f32>();
            $f::<c64>();
            $f::<c32>();
        }
    )*};
}

for_each_type! {
    exhaustive_small_shapes_covered_and_monotone => check_exhaustive_small;
    blocking_boundaries_covered_and_monotone => check_blocking_boundaries;
    tightness_ratio_at_square_sizes => report_tightness_ratios;
}

#[test]
fn random_large_shapes_covered_and_monotone() {
    check_random_large::<f64>(0x1001);
    check_random_large::<f32>(0x2002);
    check_random_large::<c64>(0x3003);
    check_random_large::<c32>(0x4004);
}

#[test]
fn team_gemm_runs_on_bound_workspace_for_all_topologies() {
    check_execution_on_bound::<f64>(11);
    check_execution_on_bound::<f32>(22);
    check_execution_on_bound::<c64>(33);
    check_execution_on_bound::<c32>(44);
}

#[test]
#[should_panic(expected = "gemm_team_scratch_bound supports f32, f64, c32 and c64")]
fn unsupported_scalar_type_panics() {
    let _ = gemm_team_scratch_bound::<u8>(16, 16, 16, 1);
}

#[cfg(feature = "f16")]
#[test]
#[should_panic(expected = "gemm_team_scratch_bound supports f32, f64, c32 and c64")]
fn f16_scalar_type_panics() {
    let _ = gemm_team_scratch_bound::<gemm::f16>(16, 16, 16, 1);
}
