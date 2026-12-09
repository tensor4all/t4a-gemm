//! `gemm_scratch_bound`: an upper bound on `gemm_scratch` that is monotone in `m`, `n` and `k`,
//! symmetric in `m` and `n`, and capped by its value at `usize::MAX` in every dimension.
//!
//! The shapes cross the boundaries where `gemm_scratch` changes: `m, n = 64` (the small-size
//! branch of the blocking), multiples of the register blocks, `k = 512` and beyond the largest
//! `kc`, where the depth is cut into chunks of equal size.

use gemm::dyn_stack::{MemBuffer, MemStack, StackReq};
use gemm::{c32, c64, gemm, gemm_scratch, gemm_scratch_bound, gemm_with_stack, Parallelism};

const DIMS: &[usize] = &[
    0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 49, 63, 64, 65, 66, 95,
    96, 97, 127, 128, 129, 191, 192, 193, 255, 256, 257, 383, 384, 385, 511, 512, 513, 1000, 1024,
    1025, 2047, 2048, 2049, 4097,
];

const DEPTHS: &[usize] = &[
    0, 1, 2, 7, 8, 63, 64, 65, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049,
    4095, 4096, 4097, 8191, 8193, 16385, 32769, 65537,
];

fn bound<T: 'static>(m: usize, n: usize, k: usize) -> StackReq {
    gemm_scratch_bound::<T>(m, n, k, Parallelism::None)
}

fn exact<T: 'static>(m: usize, n: usize, k: usize) -> StackReq {
    gemm_scratch::<T>(m, n, k, Parallelism::None)
}

/// Whether a stack sized for `big` also holds `small`.
fn holds(big: StackReq, small: StackReq) -> bool {
    big.align_bytes() != 0
        && big.size_bytes() >= small.size_bytes()
        && big.align_bytes() >= small.align_bytes()
}

fn upper_bound<T: 'static>() {
    for &m in DIMS {
        for &n in DIMS {
            for &k in DEPTHS {
                let (b, e) = (bound::<T>(m, n, k), exact::<T>(m, n, k));
                assert!(
                    holds(b, e),
                    "{}: bound {b:?} < exact {e:?} at {m} x {n} x {k}",
                    core::any::type_name::<T>(),
                );
            }
        }
    }
}

fn monotone_and_symmetric<T: 'static>() {
    let cap = bound::<T>(usize::MAX, usize::MAX, usize::MAX);
    assert!(cap.align_bytes() != 0, "the cap overflowed: {cap:?}");
    for (i, &m) in DIMS.iter().enumerate() {
        for (j, &n) in DIMS.iter().enumerate() {
            for (l, &k) in DEPTHS.iter().enumerate() {
                let here = bound::<T>(m, n, k);
                let name = core::any::type_name::<T>();
                assert_eq!(
                    here,
                    bound::<T>(n, m, k),
                    "{name}: not symmetric at {m} x {n} x {k}"
                );
                assert!(holds(cap, here), "{name}: above the cap at {m} x {n} x {k}");
                let next = [
                    DIMS.get(i + 1).map(|&m1| (m1, n, k)),
                    DIMS.get(j + 1).map(|&n1| (m, n1, k)),
                    DEPTHS.get(l + 1).map(|&k1| (m, n, k1)),
                ];
                for (m1, n1, k1) in next.into_iter().flatten() {
                    assert!(
                        holds(bound::<T>(m1, n1, k1), here),
                        "{name}: falls from {m} x {n} x {k} to {m1} x {n1} x {k1}",
                    );
                }
            }
        }
    }
}

/// What the bound is for: one stack, sized by the bound of the largest shape, holds the exact
/// scratch of every smaller product.
fn covers_every_smaller_product<T: 'static>() {
    let (m, n, k) = (300, 300, 3000);
    let big = bound::<T>(m, n, k);
    for &m1 in DIMS.iter().filter(|&&x| x <= m) {
        for &n1 in DIMS.iter().filter(|&&x| x <= n) {
            for &k1 in DEPTHS.iter().filter(|&&x| x <= k) {
                assert!(holds(big, exact::<T>(m1, n1, k1)), "{m1} x {n1} x {k1}");
            }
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
    bound_holds_the_exact_scratch => upper_bound;
    bound_is_monotone_symmetric_and_capped => monotone_and_symmetric;
    bound_of_the_largest_product_covers_the_smaller_ones => covers_every_smaller_product;
}

/// A product runs on a stack sized by the bound and gives the bits of `gemm`.
#[test]
fn a_product_runs_on_the_bound() {
    let (m, n, k) = (70, 65, 600);
    let lhs: Vec<f64> = (0..m * k).map(|i| ((i * 7 % 13) as f64) - 6.0).collect();
    let rhs: Vec<f64> = (0..k * n).map(|i| ((i * 5 % 11) as f64) - 5.0).collect();
    let mut want = vec![0.0f64; m * n];
    let mut got = vec![0.0f64; m * n];
    let mut buf = MemBuffer::new(bound::<f64>(m, n, k));
    unsafe {
        gemm(
            m,
            n,
            k,
            want.as_mut_ptr(),
            m as isize,
            1,
            false,
            lhs.as_ptr(),
            m as isize,
            1,
            rhs.as_ptr(),
            k as isize,
            1,
            0.0,
            1.0,
            false,
            false,
            false,
            Parallelism::None,
        );
        gemm_with_stack(
            m,
            n,
            k,
            got.as_mut_ptr(),
            m as isize,
            1,
            false,
            lhs.as_ptr(),
            m as isize,
            1,
            rhs.as_ptr(),
            k as isize,
            1,
            0.0,
            1.0,
            false,
            false,
            false,
            Parallelism::None,
            MemStack::new(&mut buf),
        );
    }
    assert_eq!(
        want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
    );
}
