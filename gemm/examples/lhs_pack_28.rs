//! t4a-gemm#28 microbenchmark: the `[784,128]^T x [784,10]` product of tcontract-rs#228
//! (`m = 128, n = 10, k = 784`, f32, one thread), with the LHS compact (`Am`: `lhs_rs = 1`)
//! and with `k` at unit stride (`Ak`: `lhs_rs = 784`, `lhs_cs = 1`).
//!
//! Usage: `cargo run --release -p t4a-gemm --example lhs_pack_28 [runs]`
use gemm::{gemm, Parallelism};
use std::time::Instant;

fn median_us(runs: usize, mut f: impl FnMut()) -> (f64, f64) {
    for _ in 0..50 {
        f();
    }
    let mut t = Vec::with_capacity(runs);
    for _ in 0..runs {
        let s = Instant::now();
        f();
        t.push(s.elapsed().as_secs_f64() * 1e6);
    }
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (t[runs / 2], t[runs / 10])
}

// Benchmark helper: shape, layout strides, element generator and timing parameters.
#[allow(clippy::too_many_arguments)]
fn run<T: Copy + 'static>(
    name: &str,
    runs: usize,
    m: usize,
    n: usize,
    k: usize,
    one: T,
    zero: T,
    mk: impl Fn(usize) -> T,
) {
    let a: Vec<T> = (0..m * k).map(&mk).collect();
    let b: Vec<T> = (0..k * n).map(|i| mk(i + 7)).collect();
    let mut d = vec![zero; m * n];
    let mut go = |lhs_cs: isize, lhs_rs: isize| {
        unsafe {
            gemm(
                m,
                n,
                k,
                d.as_mut_ptr(),
                m as isize,
                1,
                false,
                a.as_ptr(),
                lhs_cs,
                lhs_rs,
                b.as_ptr(),
                k as isize,
                1,
                zero,
                one,
                false,
                false,
                false,
                Parallelism::None,
            )
        };
        std::hint::black_box(&d);
    };
    let (am, am10) = median_us(runs, || go(m as isize, 1));
    let (ak, ak10) = median_us(runs, || go(1, k as isize));
    println!("{name:>4} m={m} n={n} k={k}: Am median {am:7.2} us (p10 {am10:6.2}) | Ak median {ak:7.2} us (p10 {ak10:6.2}) | Ak/Am {:.2}", ak / am);
}

fn main() {
    let runs: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(2000);
    run::<f32>("f32", runs, 128, 10, 784, 1.0, 0.0, |i| {
        (i % 97) as f32 * 0.01 - 0.4
    });
    run::<f64>("f64", runs, 128, 10, 784, 1.0, 0.0, |i| {
        (i % 97) as f64 * 0.01 - 0.4
    });
    run::<f32>("f32", runs, 64, 10, 784, 1.0, 0.0, |i| {
        (i % 97) as f32 * 0.01 - 0.4
    });
    run::<f32>("f32", runs, 126, 10, 784, 1.0, 0.0, |i| {
        (i % 97) as f32 * 0.01 - 0.4
    });
}
