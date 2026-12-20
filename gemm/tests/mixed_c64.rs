use gemm::{
    c64,
    dyn_stack::{MemBuffer, MemStack},
    gemm_mixed_c64, gemm_mixed_c64_scratch, gemm_mixed_c64_with_stack, Parallelism,
};

fn mixed_product(lhs: c64, rhs: f64) -> c64 {
    let mut dst = c64::new(0.0, 0.0);
    unsafe {
        gemm_mixed_c64(
            1,
            1,
            1,
            &mut dst,
            1,
            1,
            false,
            &lhs,
            1,
            1,
            &rhs,
            1,
            1,
            0.0,
            1.0,
            Parallelism::None,
        );
    }
    dst
}

#[test]
fn positive_infinity_times_one() {
    let lhs = c64::new(f64::INFINITY, 1.0);
    assert_eq!(mixed_product(lhs, 1.0), lhs);
}

#[test]
fn positive_infinity_times_negative_two() {
    assert_eq!(
        mixed_product(c64::new(f64::INFINITY, 1.0), -2.0),
        c64::new(f64::NEG_INFINITY, -2.0),
    );
}

#[test]
fn negative_infinity_times_one() {
    let lhs = c64::new(f64::NEG_INFINITY, 1.0);
    assert_eq!(mixed_product(lhs, 1.0), lhs);
}

#[test]
fn infinite_real_rhs_preserves_both_components() {
    for rhs in [f64::INFINITY, f64::NEG_INFINITY] {
        let result = mixed_product(c64::new(1.0, -2.0), rhs);
        assert_eq!(result.re.to_bits(), rhs.to_bits());
        assert_eq!(result.im.to_bits(), (-rhs).to_bits());
    }
}

#[test]
fn infinite_lhs_times_infinite_rhs_preserves_both_components() {
    for rhs in [f64::INFINITY, f64::NEG_INFINITY] {
        let result = mixed_product(c64::new(f64::INFINITY, -2.0), rhs);
        assert_eq!(result.re.to_bits(), rhs.to_bits());
        assert_eq!(result.im.to_bits(), (-rhs).to_bits());
    }
}

#[test]
fn real_scales_do_not_mix_complex_components() {
    let mut dst = c64::new(f64::INFINITY, 2.0);
    let lhs = c64::new(f64::INFINITY, 3.0);
    unsafe {
        gemm_mixed_c64(
            1,
            1,
            1,
            &mut dst,
            1,
            1,
            true,
            &lhs,
            1,
            1,
            &1.0_f64,
            1,
            1,
            2.0,
            3.0,
            Parallelism::None,
        );
    }
    assert_eq!(dst, c64::new(f64::INFINITY, 13.0));
}

#[test]
fn finite_product_preserves_bits() {
    let result = mixed_product(c64::new(f64::from_bits(1), 1.25), -0.5);
    assert_eq!(result.re.to_bits(), 0.0_f64.to_bits());
    assert_eq!(result.im.to_bits(), (-0.625_f64).to_bits());
}

#[test]
fn nan_imaginary_does_not_poison_real() {
    let result = mixed_product(c64::new(1.25, f64::NAN), -2.0);
    assert_eq!(result.re, -2.5);
    assert!(result.im.is_nan());
}

#[test]
fn blocked_product_matches_reference() {
    let (m, n, k) = (3, 5, 1031);
    let a: Vec<_> = (0..m * k)
        .map(|i| c64::new((i % 7) as f64 - 3.0, (i % 5) as f64 - 2.0))
        .collect();
    let b: Vec<_> = (0..k * n).map(|i| (i % 11) as f64 - 5.0).collect();
    let guard = c64::new(17.0, -11.0);
    let req = gemm_mixed_c64_scratch::<c64, f64>(m, n, k, Parallelism::None);
    let mut buf = MemBuffer::new(req);
    for (rs, cs) in [(1, m as isize + 1), (n as isize + 1, -1)] {
        let origin = if cs < 0 { n } else { 1 };
        for (read, alpha) in [(false, 1.0), (true, 0.0), (true, -0.25)] {
            let mut dst = vec![guard; (m + 1) * (n + 1)];
            let mut expected = dst.clone();
            for i in 0..m {
                for j in 0..n {
                    let mut acc = c64::new(0.0, 0.0);
                    for p in 0..k {
                        acc += a[i * k + k - 1 - p] * b[(k - 1 - p) * n + j];
                    }
                    expected[(origin as isize + i as isize * rs + j as isize * cs) as usize] =
                        acc * alpha + if read { guard } else { c64::new(0.0, 0.0) };
                }
            }
            unsafe {
                gemm_mixed_c64_with_stack(
                    m,
                    n,
                    k,
                    dst.as_mut_ptr().add(origin),
                    cs,
                    rs,
                    read,
                    a.as_ptr().add(k - 1),
                    -1,
                    k as isize,
                    b.as_ptr().add((k - 1) * n),
                    1,
                    -(n as isize),
                    1.0,
                    alpha,
                    Parallelism::None,
                    MemStack::new(&mut buf),
                );
            }
            assert_eq!(dst, expected);
            #[cfg(feature = "rayon")]
            {
                dst.fill(guard);
                unsafe {
                    gemm_mixed_c64(
                        m,
                        n,
                        k,
                        dst.as_mut_ptr().add(origin),
                        cs,
                        rs,
                        read,
                        a.as_ptr().add(k - 1),
                        -1,
                        k as isize,
                        b.as_ptr().add((k - 1) * n),
                        1,
                        -(n as isize),
                        1.0,
                        alpha,
                        Parallelism::Rayon(2),
                    );
                }
                assert_eq!(dst, expected);
            }
        }
    }
}

#[test]
fn extreme_promotion_and_zero_depth() {
    for x in [f64::MAX, f64::MIN_POSITIVE] {
        let mut out = c64::new(f64::NAN, f64::NAN);
        let a = c64::new(1.0, -1.0);
        unsafe {
            gemm_mixed_c64(
                1,
                1,
                1,
                &mut out,
                1,
                1,
                false,
                &a,
                1,
                1,
                &x,
                1,
                1,
                1.0,
                1.0,
                Parallelism::None,
            );
        }
        assert_eq!(out, c64::new(x, -x));
        for (m, n, read) in [(0, 1, false), (1, 0, false), (1, 1, true), (1, 1, false)] {
            unsafe {
                gemm_mixed_c64::<c64, f64>(
                    m,
                    n,
                    0,
                    &mut out,
                    1,
                    1,
                    read,
                    core::ptr::null(),
                    1,
                    1,
                    core::ptr::null(),
                    1,
                    1,
                    1.0,
                    f64::NAN,
                    Parallelism::None,
                );
            }
            assert_eq!(
                out,
                if m * n == 1 && !read {
                    c64::new(0.0, 0.0)
                } else {
                    c64::new(x, -x)
                }
            );
        }
    }
}

#[test]
fn short_stack_is_atomic() {
    let sentinel = c64::new(2.0, -3.0);
    let mut out = sentinel;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        gemm_mixed_c64_with_stack(
            1,
            1,
            1,
            &mut out,
            1,
            1,
            false,
            &sentinel,
            1,
            1,
            &1.0,
            1,
            1,
            0.0,
            1.0,
            Parallelism::None,
            MemStack::new(&mut []),
        );
    }));
    assert!(result.is_err());
    assert_eq!(out, sentinel);
}

#[test]
fn scale_follows_depth_block_reduction() {
    let mut lhs = [c64::new(0.0, 0.0); 513];
    lhs[0] = c64::new(f64::MAX, 3.0);
    lhs[512] = c64::new(-f64::MAX, -2.0);
    let rhs = [1.0; 513];
    let mut out = c64::new(5.0, -5.0);
    unsafe {
        gemm_mixed_c64(
            1,
            1,
            513,
            &mut out,
            1,
            1,
            true,
            lhs.as_ptr(),
            1,
            1,
            rhs.as_ptr(),
            1,
            1,
            1.0,
            2.0,
            Parallelism::None,
        );
    }
    assert_eq!(out, c64::new(5.0, -3.0));
}

#[test]
fn overflowing_real_block_does_not_poison_imaginary_sum() {
    let mut lhs = [c64::new(0.0, 0.0); 513];
    lhs[0] = c64::new(f64::MAX, 1.0);
    lhs[1] = c64::new(f64::MAX, 2.0);
    lhs[512] = c64::new(0.0, 3.0);
    let rhs = [1.0; 513];
    let mut out = c64::new(0.0, 5.0);
    unsafe {
        gemm_mixed_c64(
            1,
            1,
            513,
            &mut out,
            1,
            1,
            true,
            lhs.as_ptr(),
            1,
            1,
            rhs.as_ptr(),
            1,
            1,
            1.0,
            0.5,
            Parallelism::None,
        );
    }
    assert_eq!(out, c64::new(f64::INFINITY, 8.0));
}
