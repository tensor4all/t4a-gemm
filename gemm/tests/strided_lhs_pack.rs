//! t4a-gemm#28: end-to-end accuracy check for the vectorised transposing LHS pack (`src_cs == 1`,
//! `src_rs != 1`). Every strided `Ak` product must agree with the compact `Am` product within
//! `rel <= 7.5e-7` for `f32` / `c32` and `rel <= 1e-13` for `f64`.

use gemm::{c32, gemm, Parallelism};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

fn check_f32(m: usize, n: usize, k: usize, neg_rs: bool) {
    let mut rng = Rng((m as u64) << 32 ^ (n as u64) << 16 ^ k as u64 ^ 0x28);
    let a_compact: Vec<f32> = (0..m * k).map(|_| rng.unit() as f32).collect();
    // Build Ak (row-major, cs = 1, rs = k + 3) with optional negative row stride.
    let rs_abs = k + 3;
    let mut a_strided = vec![0.0_f32; m * rs_abs];
    let (origin, rs) = if neg_rs {
        ((m - 1) * rs_abs, -(rs_abs as isize))
    } else {
        (0, rs_abs as isize)
    };
    for j in 0..k {
        for i in 0..m {
            let idx = (origin as isize + i as isize * rs + j as isize) as usize;
            a_strided[idx] = a_compact[i + j * m];
        }
    }
    let b: Vec<f32> = (0..k * n).map(|_| rng.unit() as f32).collect();
    let mut dst_compact = vec![0.0_f32; m * n];
    let mut dst_strided = vec![0.0_f32; m * n];
    unsafe {
        gemm(
            m,
            n,
            k,
            dst_compact.as_mut_ptr(),
            m as isize,
            1,
            false,
            a_compact.as_ptr(),
            m as isize,
            1,
            b.as_ptr(),
            k as isize,
            1,
            0.0_f32,
            1.0_f32,
            false,
            false,
            false,
            Parallelism::None,
        );
        gemm(
            m,
            n,
            k,
            dst_strided.as_mut_ptr(),
            m as isize,
            1,
            false,
            a_strided.as_ptr().add(origin),
            1,
            rs,
            b.as_ptr(),
            k as isize,
            1,
            0.0_f32,
            1.0_f32,
            false,
            false,
            false,
            Parallelism::None,
        );
    }
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&c, &s) in dst_compact.iter().zip(&dst_strided) {
        let d = (c - s) as f64;
        num += d * d;
        den += (c as f64) * (c as f64);
    }
    let rel = num.sqrt() / den.sqrt().max(1e-30);
    assert!(
        rel <= 7.5e-7,
        "f32 m={m} n={n} k={k} neg_rs={neg_rs}: rel={rel}"
    );
}

fn check_f64(m: usize, n: usize, k: usize, neg_rs: bool) {
    let mut rng = Rng((m as u64) << 32 ^ (n as u64) << 16 ^ k as u64 ^ 0x64);
    let a_compact: Vec<f64> = (0..m * k).map(|_| rng.unit()).collect();
    let rs_abs = k + 3;
    let mut a_strided = vec![0.0_f64; m * rs_abs];
    let (origin, rs) = if neg_rs {
        ((m - 1) * rs_abs, -(rs_abs as isize))
    } else {
        (0, rs_abs as isize)
    };
    for j in 0..k {
        for i in 0..m {
            let idx = (origin as isize + i as isize * rs + j as isize) as usize;
            a_strided[idx] = a_compact[i + j * m];
        }
    }
    let b: Vec<f64> = (0..k * n).map(|_| rng.unit()).collect();
    let mut dst_compact = vec![0.0_f64; m * n];
    let mut dst_strided = vec![0.0_f64; m * n];
    unsafe {
        gemm(
            m,
            n,
            k,
            dst_compact.as_mut_ptr(),
            m as isize,
            1,
            false,
            a_compact.as_ptr(),
            m as isize,
            1,
            b.as_ptr(),
            k as isize,
            1,
            0.0_f64,
            1.0_f64,
            false,
            false,
            false,
            Parallelism::None,
        );
        gemm(
            m,
            n,
            k,
            dst_strided.as_mut_ptr(),
            m as isize,
            1,
            false,
            a_strided.as_ptr().add(origin),
            1,
            rs,
            b.as_ptr(),
            k as isize,
            1,
            0.0_f64,
            1.0_f64,
            false,
            false,
            false,
            Parallelism::None,
        );
    }
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&c, &s) in dst_compact.iter().zip(&dst_strided) {
        let d = c - s;
        num += d * d;
        den += c * c;
    }
    let rel = num.sqrt() / den.sqrt().max(1e-30);
    assert!(
        rel <= 1e-13,
        "f64 m={m} n={n} k={k} neg_rs={neg_rs}: rel={rel}"
    );
}

fn check_c32(m: usize, n: usize, k: usize) {
    let mut rng = Rng((m as u64) << 32 ^ (n as u64) << 16 ^ k as u64 ^ 0xc32);
    let a_compact: Vec<c32> = (0..m * k)
        .map(|_| c32::new(rng.unit() as f32, rng.unit() as f32))
        .collect();
    let rs = k + 2;
    let mut a_strided = vec![c32::new(0.0, 0.0); m * rs];
    for j in 0..k {
        for i in 0..m {
            a_strided[i * rs + j] = a_compact[i + j * m];
        }
    }
    let b: Vec<c32> = (0..k * n)
        .map(|_| c32::new(rng.unit() as f32, rng.unit() as f32))
        .collect();
    let mut dst_compact = vec![c32::new(0.0, 0.0); m * n];
    let mut dst_strided = vec![c32::new(0.0, 0.0); m * n];
    unsafe {
        gemm(
            m,
            n,
            k,
            dst_compact.as_mut_ptr(),
            m as isize,
            1,
            false,
            a_compact.as_ptr(),
            m as isize,
            1,
            b.as_ptr(),
            k as isize,
            1,
            c32::new(0.0, 0.0),
            c32::new(1.0, 0.0),
            false,
            false,
            false,
            Parallelism::None,
        );
        gemm(
            m,
            n,
            k,
            dst_strided.as_mut_ptr(),
            m as isize,
            1,
            false,
            a_strided.as_ptr(),
            1,
            rs as isize,
            b.as_ptr(),
            k as isize,
            1,
            c32::new(0.0, 0.0),
            c32::new(1.0, 0.0),
            false,
            false,
            false,
            Parallelism::None,
        );
    }
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (&c, &s) in dst_compact.iter().zip(&dst_strided) {
        let dr = (c.re - s.re) as f64;
        let di = (c.im - s.im) as f64;
        num += dr * dr + di * di;
        den += (c.re as f64) * (c.re as f64) + (c.im as f64) * (c.im as f64);
    }
    let rel = num.sqrt() / den.sqrt().max(1e-30);
    assert!(rel <= 7.5e-7, "c32 m={m} n={n} k={k}: rel={rel}");
}

#[test]
fn strided_ak_matches_compact_am_within_tolerance() {
    let shapes = [
        (128, 10, 784), // tcontract-rs#228 shape
        (64, 10, 784),
        (126, 10, 784),
        (1, 10, 784),
        (7, 13, 65),
        (33, 25, 131),
        (256, 32, 257),
    ];
    for &(m, n, k) in &shapes {
        for neg_rs in [false, true] {
            check_f32(m, n, k, neg_rs);
            check_f64(m, n, k, neg_rs);
        }
        check_c32(m, n, k);
    }
}
