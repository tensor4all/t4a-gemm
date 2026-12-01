//! t4a-gemm#28: `pack_lhs` alone, f32/f64, `m = 128`, `k = 784`, `Ak` layout (`cs = 1`, `rs = 784`),
//! `MR` as the NEON microkernels use it. Isolates the pack from the microkernel.
//!
//! Usage: `cargo run --release -p t4a-gemm-common --example pack_lhs_28`
use gemm_common::pack_operands::pack_lhs;
use gemm_common::simd::Scalar;
use gemm_common::Ptr;
use std::time::Instant;

fn bench<T: Copy + Default, const N: usize, const MR: usize>(
    name: &str,
    m: usize,
    k: usize,
    rs: isize,
    cs: isize,
) {
    let span = if cs == 1 {
        (m - 1) * rs as usize + k
    } else {
        (k - 1) * cs as usize + m
    };
    let src = vec![T::default(); span + 8];
    let mut dst = vec![T::default(); k * MR * m.div_ceil(MR) + 64];
    let stride = k * MR;
    let mut run = || unsafe {
        pack_lhs::<T, N, MR, Scalar>(
            Scalar,
            m,
            k,
            Ptr(dst.as_mut_ptr()),
            Ptr(src.as_ptr() as *mut T),
            cs,
            rs,
            stride,
        )
    };
    for _ in 0..20000 {
        run();
    }
    let mut t: Vec<f64> = (0..5000)
        .map(|_| {
            let s = Instant::now();
            run();
            s.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "{name:<28} m={m} k={k} rs={rs:<4} cs={cs:<4} MR={MR:<2}: median {:7.2} us  p10 {:7.2} us",
        t[2500], t[500]
    );
}

fn main() {
    for _ in 0..2 {
        bench::<f32, 4, 8>("f32 Ak (cs=1)", 128, 784, 784, 1);
        bench::<f32, 4, 16>("f32 Ak (cs=1)", 128, 784, 784, 1);
        bench::<f32, 4, 8>("f32 Am (rs=1, copy path)", 128, 784, 1, 128);
        bench::<f32, 4, 8>("f32 both strided (fallback)", 128, 784, 784, 3);
        bench::<f64, 2, 8>("f64 Ak (cs=1)", 128, 784, 784, 1);
        bench::<f64, 2, 4>("f64 Ak (cs=1)", 128, 784, 784, 1);
    }
}
