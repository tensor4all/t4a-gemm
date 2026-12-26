use crate::simd::Simd;

#[inline(always)]
pub fn quick_zero<T: Copy>(slice: &mut [core::mem::MaybeUninit<T>]) {
    let n = slice.len();
    match n {
        1 => unsafe { *(slice.as_mut_ptr() as *mut [T; 1]) = core::mem::zeroed() },
        2 => unsafe { *(slice.as_mut_ptr() as *mut [T; 2]) = core::mem::zeroed() },
        3 => unsafe { *(slice.as_mut_ptr() as *mut [T; 3]) = core::mem::zeroed() },
        4 => unsafe { *(slice.as_mut_ptr() as *mut [T; 4]) = core::mem::zeroed() },
        5 => unsafe { *(slice.as_mut_ptr() as *mut [T; 5]) = core::mem::zeroed() },
        6 => unsafe { *(slice.as_mut_ptr() as *mut [T; 6]) = core::mem::zeroed() },
        7 => unsafe { *(slice.as_mut_ptr() as *mut [T; 7]) = core::mem::zeroed() },
        8 => unsafe { *(slice.as_mut_ptr() as *mut [T; 8]) = core::mem::zeroed() },
        9 => unsafe { *(slice.as_mut_ptr() as *mut [T; 9]) = core::mem::zeroed() },
        10 => unsafe { *(slice.as_mut_ptr() as *mut [T; 10]) = core::mem::zeroed() },
        11 => unsafe { *(slice.as_mut_ptr() as *mut [T; 11]) = core::mem::zeroed() },
        12 => unsafe { *(slice.as_mut_ptr() as *mut [T; 12]) = core::mem::zeroed() },
        13 => unsafe { *(slice.as_mut_ptr() as *mut [T; 13]) = core::mem::zeroed() },
        14 => unsafe { *(slice.as_mut_ptr() as *mut [T; 14]) = core::mem::zeroed() },
        15 => unsafe { *(slice.as_mut_ptr() as *mut [T; 15]) = core::mem::zeroed() },
        16 => unsafe { *(slice.as_mut_ptr() as *mut [T; 16]) = core::mem::zeroed() },
        17 => unsafe { *(slice.as_mut_ptr() as *mut [T; 17]) = core::mem::zeroed() },
        18 => unsafe { *(slice.as_mut_ptr() as *mut [T; 18]) = core::mem::zeroed() },
        19 => unsafe { *(slice.as_mut_ptr() as *mut [T; 19]) = core::mem::zeroed() },
        20 => unsafe { *(slice.as_mut_ptr() as *mut [T; 20]) = core::mem::zeroed() },
        21 => unsafe { *(slice.as_mut_ptr() as *mut [T; 21]) = core::mem::zeroed() },
        22 => unsafe { *(slice.as_mut_ptr() as *mut [T; 22]) = core::mem::zeroed() },
        23 => unsafe { *(slice.as_mut_ptr() as *mut [T; 23]) = core::mem::zeroed() },
        24 => unsafe { *(slice.as_mut_ptr() as *mut [T; 24]) = core::mem::zeroed() },
        25 => unsafe { *(slice.as_mut_ptr() as *mut [T; 25]) = core::mem::zeroed() },
        26 => unsafe { *(slice.as_mut_ptr() as *mut [T; 26]) = core::mem::zeroed() },
        27 => unsafe { *(slice.as_mut_ptr() as *mut [T; 27]) = core::mem::zeroed() },
        28 => unsafe { *(slice.as_mut_ptr() as *mut [T; 28]) = core::mem::zeroed() },
        29 => unsafe { *(slice.as_mut_ptr() as *mut [T; 29]) = core::mem::zeroed() },
        30 => unsafe { *(slice.as_mut_ptr() as *mut [T; 30]) = core::mem::zeroed() },
        31 => unsafe { *(slice.as_mut_ptr() as *mut [T; 31]) = core::mem::zeroed() },
        32 => unsafe { *(slice.as_mut_ptr() as *mut [T; 32]) = core::mem::zeroed() },
        33 => unsafe { *(slice.as_mut_ptr() as *mut [T; 33]) = core::mem::zeroed() },
        34 => unsafe { *(slice.as_mut_ptr() as *mut [T; 34]) = core::mem::zeroed() },
        35 => unsafe { *(slice.as_mut_ptr() as *mut [T; 35]) = core::mem::zeroed() },
        36 => unsafe { *(slice.as_mut_ptr() as *mut [T; 36]) = core::mem::zeroed() },
        37 => unsafe { *(slice.as_mut_ptr() as *mut [T; 37]) = core::mem::zeroed() },
        38 => unsafe { *(slice.as_mut_ptr() as *mut [T; 38]) = core::mem::zeroed() },
        39 => unsafe { *(slice.as_mut_ptr() as *mut [T; 39]) = core::mem::zeroed() },
        40 => unsafe { *(slice.as_mut_ptr() as *mut [T; 40]) = core::mem::zeroed() },
        41 => unsafe { *(slice.as_mut_ptr() as *mut [T; 41]) = core::mem::zeroed() },
        42 => unsafe { *(slice.as_mut_ptr() as *mut [T; 42]) = core::mem::zeroed() },
        43 => unsafe { *(slice.as_mut_ptr() as *mut [T; 43]) = core::mem::zeroed() },
        44 => unsafe { *(slice.as_mut_ptr() as *mut [T; 44]) = core::mem::zeroed() },
        45 => unsafe { *(slice.as_mut_ptr() as *mut [T; 45]) = core::mem::zeroed() },
        46 => unsafe { *(slice.as_mut_ptr() as *mut [T; 46]) = core::mem::zeroed() },
        47 => unsafe { *(slice.as_mut_ptr() as *mut [T; 47]) = core::mem::zeroed() },
        48 => unsafe { *(slice.as_mut_ptr() as *mut [T; 48]) = core::mem::zeroed() },
        49 => unsafe { *(slice.as_mut_ptr() as *mut [T; 49]) = core::mem::zeroed() },
        50 => unsafe { *(slice.as_mut_ptr() as *mut [T; 50]) = core::mem::zeroed() },
        51 => unsafe { *(slice.as_mut_ptr() as *mut [T; 51]) = core::mem::zeroed() },
        52 => unsafe { *(slice.as_mut_ptr() as *mut [T; 52]) = core::mem::zeroed() },
        53 => unsafe { *(slice.as_mut_ptr() as *mut [T; 53]) = core::mem::zeroed() },
        54 => unsafe { *(slice.as_mut_ptr() as *mut [T; 54]) = core::mem::zeroed() },
        55 => unsafe { *(slice.as_mut_ptr() as *mut [T; 55]) = core::mem::zeroed() },
        56 => unsafe { *(slice.as_mut_ptr() as *mut [T; 56]) = core::mem::zeroed() },
        57 => unsafe { *(slice.as_mut_ptr() as *mut [T; 57]) = core::mem::zeroed() },
        58 => unsafe { *(slice.as_mut_ptr() as *mut [T; 58]) = core::mem::zeroed() },
        59 => unsafe { *(slice.as_mut_ptr() as *mut [T; 59]) = core::mem::zeroed() },
        60 => unsafe { *(slice.as_mut_ptr() as *mut [T; 60]) = core::mem::zeroed() },
        61 => unsafe { *(slice.as_mut_ptr() as *mut [T; 61]) = core::mem::zeroed() },
        62 => unsafe { *(slice.as_mut_ptr() as *mut [T; 62]) = core::mem::zeroed() },
        63 => unsafe { *(slice.as_mut_ptr() as *mut [T; 63]) = core::mem::zeroed() },
        64 => unsafe { *(slice.as_mut_ptr() as *mut [T; 64]) = core::mem::zeroed() },
        _ => {
            for value in slice {
                *value = unsafe { core::mem::zeroed() };
            }
        }
    }
}

#[inline(always)]
unsafe fn quick_copy<T: Copy>(dst: *mut T, src: *const T, n: usize) {
    match n {
        1 => unsafe { *(dst as *mut [T; 1]) = *(src as *const [T; 1]) },
        2 => unsafe { *(dst as *mut [T; 2]) = *(src as *const [T; 2]) },
        3 => unsafe { *(dst as *mut [T; 3]) = *(src as *const [T; 3]) },
        4 => unsafe { *(dst as *mut [T; 4]) = *(src as *const [T; 4]) },
        5 => unsafe { *(dst as *mut [T; 5]) = *(src as *const [T; 5]) },
        6 => unsafe { *(dst as *mut [T; 6]) = *(src as *const [T; 6]) },
        7 => unsafe { *(dst as *mut [T; 7]) = *(src as *const [T; 7]) },
        8 => unsafe { *(dst as *mut [T; 8]) = *(src as *const [T; 8]) },
        9 => unsafe { *(dst as *mut [T; 9]) = *(src as *const [T; 9]) },
        10 => unsafe { *(dst as *mut [T; 10]) = *(src as *const [T; 10]) },
        11 => unsafe { *(dst as *mut [T; 11]) = *(src as *const [T; 11]) },
        12 => unsafe { *(dst as *mut [T; 12]) = *(src as *const [T; 12]) },
        13 => unsafe { *(dst as *mut [T; 13]) = *(src as *const [T; 13]) },
        14 => unsafe { *(dst as *mut [T; 14]) = *(src as *const [T; 14]) },
        15 => unsafe { *(dst as *mut [T; 15]) = *(src as *const [T; 15]) },
        16 => unsafe { *(dst as *mut [T; 16]) = *(src as *const [T; 16]) },
        17 => unsafe { *(dst as *mut [T; 17]) = *(src as *const [T; 17]) },
        18 => unsafe { *(dst as *mut [T; 18]) = *(src as *const [T; 18]) },
        19 => unsafe { *(dst as *mut [T; 19]) = *(src as *const [T; 19]) },
        20 => unsafe { *(dst as *mut [T; 20]) = *(src as *const [T; 20]) },
        21 => unsafe { *(dst as *mut [T; 21]) = *(src as *const [T; 21]) },
        22 => unsafe { *(dst as *mut [T; 22]) = *(src as *const [T; 22]) },
        23 => unsafe { *(dst as *mut [T; 23]) = *(src as *const [T; 23]) },
        24 => unsafe { *(dst as *mut [T; 24]) = *(src as *const [T; 24]) },
        25 => unsafe { *(dst as *mut [T; 25]) = *(src as *const [T; 25]) },
        26 => unsafe { *(dst as *mut [T; 26]) = *(src as *const [T; 26]) },
        27 => unsafe { *(dst as *mut [T; 27]) = *(src as *const [T; 27]) },
        28 => unsafe { *(dst as *mut [T; 28]) = *(src as *const [T; 28]) },
        29 => unsafe { *(dst as *mut [T; 29]) = *(src as *const [T; 29]) },
        30 => unsafe { *(dst as *mut [T; 30]) = *(src as *const [T; 30]) },
        31 => unsafe { *(dst as *mut [T; 31]) = *(src as *const [T; 31]) },
        32 => unsafe { *(dst as *mut [T; 32]) = *(src as *const [T; 32]) },
        33 => unsafe { *(dst as *mut [T; 33]) = *(src as *const [T; 33]) },
        34 => unsafe { *(dst as *mut [T; 34]) = *(src as *const [T; 34]) },
        35 => unsafe { *(dst as *mut [T; 35]) = *(src as *const [T; 35]) },
        36 => unsafe { *(dst as *mut [T; 36]) = *(src as *const [T; 36]) },
        37 => unsafe { *(dst as *mut [T; 37]) = *(src as *const [T; 37]) },
        38 => unsafe { *(dst as *mut [T; 38]) = *(src as *const [T; 38]) },
        39 => unsafe { *(dst as *mut [T; 39]) = *(src as *const [T; 39]) },
        40 => unsafe { *(dst as *mut [T; 40]) = *(src as *const [T; 40]) },
        41 => unsafe { *(dst as *mut [T; 41]) = *(src as *const [T; 41]) },
        42 => unsafe { *(dst as *mut [T; 42]) = *(src as *const [T; 42]) },
        43 => unsafe { *(dst as *mut [T; 43]) = *(src as *const [T; 43]) },
        44 => unsafe { *(dst as *mut [T; 44]) = *(src as *const [T; 44]) },
        45 => unsafe { *(dst as *mut [T; 45]) = *(src as *const [T; 45]) },
        46 => unsafe { *(dst as *mut [T; 46]) = *(src as *const [T; 46]) },
        47 => unsafe { *(dst as *mut [T; 47]) = *(src as *const [T; 47]) },
        48 => unsafe { *(dst as *mut [T; 48]) = *(src as *const [T; 48]) },
        49 => unsafe { *(dst as *mut [T; 49]) = *(src as *const [T; 49]) },
        50 => unsafe { *(dst as *mut [T; 50]) = *(src as *const [T; 50]) },
        51 => unsafe { *(dst as *mut [T; 51]) = *(src as *const [T; 51]) },
        52 => unsafe { *(dst as *mut [T; 52]) = *(src as *const [T; 52]) },
        53 => unsafe { *(dst as *mut [T; 53]) = *(src as *const [T; 53]) },
        54 => unsafe { *(dst as *mut [T; 54]) = *(src as *const [T; 54]) },
        55 => unsafe { *(dst as *mut [T; 55]) = *(src as *const [T; 55]) },
        56 => unsafe { *(dst as *mut [T; 56]) = *(src as *const [T; 56]) },
        57 => unsafe { *(dst as *mut [T; 57]) = *(src as *const [T; 57]) },
        58 => unsafe { *(dst as *mut [T; 58]) = *(src as *const [T; 58]) },
        59 => unsafe { *(dst as *mut [T; 59]) = *(src as *const [T; 59]) },
        60 => unsafe { *(dst as *mut [T; 60]) = *(src as *const [T; 60]) },
        61 => unsafe { *(dst as *mut [T; 61]) = *(src as *const [T; 61]) },
        62 => unsafe { *(dst as *mut [T; 62]) = *(src as *const [T; 62]) },
        63 => unsafe { *(dst as *mut [T; 63]) = *(src as *const [T; 63]) },
        64 => unsafe { *(dst as *mut [T; 64]) = *(src as *const [T; 64]) },
        _ => core::ptr::copy_nonoverlapping(src, dst, n),
    }
}

#[inline(always)]
unsafe fn pack_generic_inner_loop<T: Copy, const N: usize, const DST_WIDTH: usize>(
    mut dst: *mut T,
    mut src: *const T,
    src_rs: isize,
    src_cs: isize,
    src_width: usize,
    k: usize,
) {
    if src_width == DST_WIDTH {
        if src_rs == 1 {
            for _ in 0..k {
                let val = (src as *const [T; DST_WIDTH]).read();
                (dst as *mut [T; DST_WIDTH]).write(val);

                src = src.wrapping_offset(src_cs);
                dst = dst.add(DST_WIDTH);
            }
        } else {
            for _ in 0..k {
                for j in 0..DST_WIDTH {
                    *dst.add(j) = *src.offset(j as isize * src_rs);
                }
                src = src.wrapping_offset(src_cs);
                dst = dst.add(DST_WIDTH);
            }
        }
    } else if src_width == N {
        if src_rs == 1 {
            for _ in 0..k {
                let val = (src as *const [T; N]).read();
                (dst as *mut [T; N]).write(val);

                src = src.wrapping_offset(src_cs);
                dst = dst.add(DST_WIDTH);
            }
        } else {
            for _ in 0..k {
                for j in 0..N {
                    *dst.add(j) = *src.offset(j as isize * src_rs);
                }
                src = src.wrapping_offset(src_cs);
                dst = dst.add(DST_WIDTH);
            }
        }
    } else if src_width == 2 * N {
        if src_rs == 1 {
            for _ in 0..k {
                let val0 = (src as *const [T; N]).read();
                let val1 = (src.add(N) as *const [T; N]).read();
                (dst as *mut [T; N]).write(val0);
                (dst.add(N) as *mut [T; N]).write(val1);

                src = src.wrapping_offset(src_cs);
                dst = dst.add(DST_WIDTH);
            }
        } else {
            for _ in 0..k {
                for j in 0..2 * N {
                    *dst.add(j) = *src.offset(j as isize * src_rs);
                }
                src = src.wrapping_offset(src_cs);
                dst = dst.add(DST_WIDTH);
            }
        }
    } else {
        if src_rs == 1 {
            for _ in 0..k {
                quick_copy(dst, src, src_width);
                quick_zero::<T>(core::slice::from_raw_parts_mut(
                    dst.add(src_width) as _,
                    DST_WIDTH - src_width,
                ));
                src = src.wrapping_offset(src_cs);
                dst = dst.add(DST_WIDTH);
            }
        } else {
            for _ in 0..k {
                for j in 0..src_width {
                    *dst.add(j) = *src.offset(j as isize * src_rs);
                }
                quick_zero::<T>(core::slice::from_raw_parts_mut(
                    dst.add(src_width) as _,
                    DST_WIDTH - src_width,
                ));
                src = src.wrapping_offset(src_cs);
                dst = dst.add(DST_WIDTH);
            }
        }
    }
}

#[inline(always)]
unsafe fn pack_generic<T: Copy, const N: usize, const DST_WIDTH: usize>(
    m: usize,
    k: usize,
    mut dst: *mut T,
    mut src: *const T,
    src_cs: isize,
    src_rs: isize,
    dst_stride: usize,
) {
    let m_width = m / DST_WIDTH * DST_WIDTH;

    let mut i = 0;
    while i < m_width {
        pack_generic_inner_loop::<_, N, DST_WIDTH>(dst, src, src_rs, src_cs, DST_WIDTH, k);
        src = src.wrapping_offset(src_rs * DST_WIDTH as isize);
        dst = dst.add(dst_stride);

        i += DST_WIDTH;
    }
    if i < m {
        pack_generic_inner_loop::<_, N, DST_WIDTH>(dst, src, src_rs, src_cs, m - i, k);
    }
}

/// # Safety
///
/// `src` must be readable as an `m x k` matrix with element strides `src_cs` (depth) and
/// `src_rs` (rows), `dst` must be writable for `ceil(m / MR)` panels of `dst_stride` elements
/// each with `dst_stride >= MR * k`, and `src` and `dst` must not overlap.
// Kernel ABI: the pointer/stride arguments mirror the matrix layout; a struct would change the
// call ABI of every kernel entry point.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub unsafe fn pack_lhs<T: Copy, const N: usize, const MR: usize, S: Simd>(
    _: S,
    m: usize,
    k: usize,
    dst: crate::Ptr<T>,
    src: crate::Ptr<T>,
    src_cs: isize,
    src_rs: isize,
    dst_stride: usize,
) {
    let dst = dst.0;
    let src = src.0;
    // A source with `k` at unit stride and a non-unit row stride is a transpose: the scalar
    // path gathers `MR` elements at stride `src_rs` for every `k`. Load `W` consecutive `k` of
    // `W` rows instead and transpose in registers. Selected at run time; the scalar path
    // below stays the fallback for every other stride pattern, element size and tail.
    #[cfg(all(target_arch = "aarch64", feature = "std"))]
    if src_cs == 1
        && src_rs != 1
        && neon_pack::try_pack::<T, N, MR>(m, k, dst, src, src_rs, dst_stride)
    {
        return;
    }
    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "std"))]
    if src_cs == 1
        && src_rs != 1
        && x86_pack::try_pack::<T, N, MR>(m, k, dst, src, src_rs, dst_stride)
    {
        return;
    }
    S::vectorize(
        #[inline(always)]
        || pack_generic::<T, N, MR>(m, k, dst, src, src_cs, src_rs, dst_stride),
    );
}

/// NEON transposing LHS pack (t4a-gemm#28), for 4-byte elements (`f32`) only. A pure copy: every
/// element moves as raw `u32` bits, so the packed buffer is byte-identical to [`pack_generic`]'s on every
/// element the panels define. Padding lanes of a short last panel are not part of that promise: the
/// scalar path zeroes them in some branches and leaves them unwritten in others, and the microkernel
/// discards them.
/// 8-byte elements (`f64`, `c32`) stay on the scalar path: a 2x2 `u64` transpose variant tried
/// during development did not win consistently (see the PR; that variant is not in the tree).
#[cfg(all(target_arch = "aarch64", feature = "std"))]
mod neon_pack {
    use core::arch::aarch64::*;

    trait Lane: Copy {
        /// Elements per 128-bit vector, i.e. the `k` and row block of the register transpose.
        const W: usize;
        /// Transposes the `W x W` block at `src` (row stride `rs`) into `W` stores of `W`
        /// rows at `dst`, `ld` elements apart.
        unsafe fn transpose(src: *const Self, rs: isize, dst: *mut Self, ld: usize);
    }

    impl Lane for u32 {
        const W: usize = 4;
        #[inline(always)]
        unsafe fn transpose(src: *const u32, rs: isize, dst: *mut u32, ld: usize) {
            let r0 = vld1q_u32(src);
            let r1 = vld1q_u32(src.wrapping_offset(rs));
            let r2 = vld1q_u32(src.wrapping_offset(2 * rs));
            let r3 = vld1q_u32(src.wrapping_offset(3 * rs));
            let t0 = vreinterpretq_u64_u32(vtrn1q_u32(r0, r1));
            let t1 = vreinterpretq_u64_u32(vtrn2q_u32(r0, r1));
            let t2 = vreinterpretq_u64_u32(vtrn1q_u32(r2, r3));
            let t3 = vreinterpretq_u64_u32(vtrn2q_u32(r2, r3));
            vst1q_u32(dst, vreinterpretq_u32_u64(vtrn1q_u64(t0, t2)));
            vst1q_u32(dst.add(ld), vreinterpretq_u32_u64(vtrn1q_u64(t1, t3)));
            vst1q_u32(dst.add(2 * ld), vreinterpretq_u32_u64(vtrn2q_u64(t0, t2)));
            vst1q_u32(dst.add(3 * ld), vreinterpretq_u32_u64(vtrn2q_u64(t1, t3)));
        }
    }

    #[target_feature(enable = "neon")]
    unsafe fn pack<T: Copy, E: Lane, const N: usize, const MR: usize>(
        m: usize,
        k: usize,
        mut dst: *mut T,
        mut src: *const T,
        src_rs: isize,
        dst_stride: usize,
    ) {
        let w = E::W;
        let k_vec = k / w * w;
        let mut i = 0;
        while i < m {
            let width = MR.min(m - i);
            let groups = width / w;
            let mut kk = 0;
            while kk < k_vec {
                for g in 0..groups {
                    E::transpose(
                        src.wrapping_offset((g * w) as isize * src_rs)
                            .wrapping_add(kk) as *const E,
                        src_rs,
                        dst.add(kk * MR + g * w) as *mut E,
                        MR,
                    );
                }
                // rows that do not fill a vector, then the zero padding of a short panel
                for t in 0..w {
                    for r in groups * w..width {
                        *dst.add((kk + t) * MR + r) =
                            *src.wrapping_offset(r as isize * src_rs).add(kk + t);
                    }
                    super::quick_zero::<T>(core::slice::from_raw_parts_mut(
                        dst.add((kk + t) * MR + width) as _,
                        MR - width,
                    ));
                }
                kk += w;
            }
            if k_vec < k {
                super::pack_generic_inner_loop::<T, N, MR>(
                    dst.add(k_vec * MR),
                    src.wrapping_add(k_vec),
                    src_rs,
                    1,
                    width,
                    k - k_vec,
                );
            }
            src = src.wrapping_offset(src_rs * MR as isize);
            dst = dst.add(dst_stride);
            i += MR;
        }
    }

    /// Packs and returns `true` if the element size and `MR` suit the register transpose and
    /// NEON is present; returns `false` without touching `dst` otherwise.
    #[inline(always)]
    pub unsafe fn try_pack<T: Copy, const N: usize, const MR: usize>(
        m: usize,
        k: usize,
        dst: *mut T,
        src: *const T,
        src_rs: isize,
        dst_stride: usize,
    ) -> bool {
        if !crate::feature_detected!("neon") {
            return false;
        }
        match core::mem::size_of::<T>() {
            4 if MR % 4 == 0 => pack::<T, u32, N, MR>(m, k, dst, src, src_rs, dst_stride),
            _ => return false,
        }
        true
    }
}

/// x86/x86_64 transposing LHS pack (t4a-gemm#28), matching [`neon_pack`]'s shape for `src_cs == 1`
/// and `src_rs != 1`:
/// - 4-byte elements (`f32`): 8x8 `u32` AVX2 transpose when `MR % 8 == 0`, else 4x4 `u32` SSE2
///   transpose when `MR % 4 == 0`.
/// - 8-byte elements (`f64`, `c32`): 4x4 `u64` AVX2 transpose when `MR % 4 == 0`.
///
/// Every element moves as raw integer bits (`u32` / `u64`), so the packed buffer is byte-identical
/// to [`pack_generic`]'s on every defined element.
#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), feature = "std"))]
mod x86_pack {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    #[inline(always)]
    unsafe fn pack_with<T: Copy, E: Copy, const W: usize, const N: usize, const MR: usize>(
        m: usize,
        k: usize,
        mut dst: *mut T,
        mut src: *const T,
        src_rs: isize,
        dst_stride: usize,
        transpose: impl Fn(*const E, isize, *mut E, usize),
    ) {
        let k_vec = k / W * W;
        let mut i = 0;
        while i < m {
            let width = MR.min(m - i);
            let groups = width / W;
            let mut kk = 0;
            while kk < k_vec {
                for g in 0..groups {
                    transpose(
                        src.wrapping_offset((g * W) as isize * src_rs)
                            .wrapping_add(kk) as *const E,
                        src_rs,
                        dst.add(kk * MR + g * W) as *mut E,
                        MR,
                    );
                }
                if width < MR {
                    for t in 0..W {
                        for r in groups * W..width {
                            *dst.add((kk + t) * MR + r) =
                                *src.wrapping_offset(r as isize * src_rs).add(kk + t);
                        }
                        super::quick_zero::<T>(core::slice::from_raw_parts_mut(
                            dst.add((kk + t) * MR + width) as _,
                            MR - width,
                        ));
                    }
                }
                kk += W;
            }
            if k_vec < k {
                super::pack_generic_inner_loop::<T, N, MR>(
                    dst.add(k_vec * MR),
                    src.wrapping_add(k_vec),
                    src_rs,
                    1,
                    width,
                    k - k_vec,
                );
            }
            src = src.wrapping_offset(src_rs * MR as isize);
            dst = dst.wrapping_add(dst_stride);
            i += MR;
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn pack_avx2_u32<T: Copy, const N: usize, const MR: usize>(
        m: usize,
        k: usize,
        dst: *mut T,
        src: *const T,
        src_rs: isize,
        dst_stride: usize,
    ) {
        pack_with::<T, u32, 8, N, MR>(
            m,
            k,
            dst,
            src,
            src_rs,
            dst_stride,
            #[inline(always)]
            |src, rs, dst, ld| {
                let r0 = _mm256_loadu_si256(src as *const __m256i);
                let r1 = _mm256_loadu_si256(src.wrapping_offset(rs) as *const __m256i);
                let r2 = _mm256_loadu_si256(src.wrapping_offset(2 * rs) as *const __m256i);
                let r3 = _mm256_loadu_si256(src.wrapping_offset(3 * rs) as *const __m256i);
                let r4 = _mm256_loadu_si256(src.wrapping_offset(4 * rs) as *const __m256i);
                let r5 = _mm256_loadu_si256(src.wrapping_offset(5 * rs) as *const __m256i);
                let r6 = _mm256_loadu_si256(src.wrapping_offset(6 * rs) as *const __m256i);
                let r7 = _mm256_loadu_si256(src.wrapping_offset(7 * rs) as *const __m256i);

                let t0 = _mm256_unpacklo_epi32(r0, r1);
                let t1 = _mm256_unpackhi_epi32(r0, r1);
                let t2 = _mm256_unpacklo_epi32(r2, r3);
                let t3 = _mm256_unpackhi_epi32(r2, r3);
                let t4 = _mm256_unpacklo_epi32(r4, r5);
                let t5 = _mm256_unpackhi_epi32(r4, r5);
                let t6 = _mm256_unpacklo_epi32(r6, r7);
                let t7 = _mm256_unpackhi_epi32(r6, r7);

                let u0 = _mm256_unpacklo_epi64(t0, t2);
                let u1 = _mm256_unpackhi_epi64(t0, t2);
                let u2 = _mm256_unpacklo_epi64(t1, t3);
                let u3 = _mm256_unpackhi_epi64(t1, t3);
                let u4 = _mm256_unpacklo_epi64(t4, t6);
                let u5 = _mm256_unpackhi_epi64(t4, t6);
                let u6 = _mm256_unpacklo_epi64(t5, t7);
                let u7 = _mm256_unpackhi_epi64(t5, t7);

                _mm256_storeu_si256(dst as *mut __m256i, _mm256_permute2x128_si256(u0, u4, 0x20));
                _mm256_storeu_si256(
                    dst.add(ld) as *mut __m256i,
                    _mm256_permute2x128_si256(u1, u5, 0x20),
                );
                _mm256_storeu_si256(
                    dst.add(2 * ld) as *mut __m256i,
                    _mm256_permute2x128_si256(u2, u6, 0x20),
                );
                _mm256_storeu_si256(
                    dst.add(3 * ld) as *mut __m256i,
                    _mm256_permute2x128_si256(u3, u7, 0x20),
                );
                _mm256_storeu_si256(
                    dst.add(4 * ld) as *mut __m256i,
                    _mm256_permute2x128_si256(u0, u4, 0x31),
                );
                _mm256_storeu_si256(
                    dst.add(5 * ld) as *mut __m256i,
                    _mm256_permute2x128_si256(u1, u5, 0x31),
                );
                _mm256_storeu_si256(
                    dst.add(6 * ld) as *mut __m256i,
                    _mm256_permute2x128_si256(u2, u6, 0x31),
                );
                _mm256_storeu_si256(
                    dst.add(7 * ld) as *mut __m256i,
                    _mm256_permute2x128_si256(u3, u7, 0x31),
                );
            },
        );
    }

    #[target_feature(enable = "sse2")]
    unsafe fn pack_sse2_u32<T: Copy, const N: usize, const MR: usize>(
        m: usize,
        k: usize,
        dst: *mut T,
        src: *const T,
        src_rs: isize,
        dst_stride: usize,
    ) {
        pack_with::<T, u32, 4, N, MR>(
            m,
            k,
            dst,
            src,
            src_rs,
            dst_stride,
            #[inline(always)]
            |src, rs, dst, ld| {
                let r0 = _mm_loadu_si128(src as *const __m128i);
                let r1 = _mm_loadu_si128(src.wrapping_offset(rs) as *const __m128i);
                let r2 = _mm_loadu_si128(src.wrapping_offset(2 * rs) as *const __m128i);
                let r3 = _mm_loadu_si128(src.wrapping_offset(3 * rs) as *const __m128i);

                let t0 = _mm_unpacklo_epi32(r0, r1);
                let t1 = _mm_unpackhi_epi32(r0, r1);
                let t2 = _mm_unpacklo_epi32(r2, r3);
                let t3 = _mm_unpackhi_epi32(r2, r3);

                _mm_storeu_si128(dst as *mut __m128i, _mm_unpacklo_epi64(t0, t2));
                _mm_storeu_si128(dst.add(ld) as *mut __m128i, _mm_unpackhi_epi64(t0, t2));
                _mm_storeu_si128(dst.add(2 * ld) as *mut __m128i, _mm_unpacklo_epi64(t1, t3));
                _mm_storeu_si128(dst.add(3 * ld) as *mut __m128i, _mm_unpackhi_epi64(t1, t3));
            },
        );
    }

    #[target_feature(enable = "avx2")]
    unsafe fn pack_avx2_u64<T: Copy, const N: usize, const MR: usize>(
        m: usize,
        k: usize,
        dst: *mut T,
        src: *const T,
        src_rs: isize,
        dst_stride: usize,
    ) {
        pack_with::<T, u64, 4, N, MR>(
            m,
            k,
            dst,
            src,
            src_rs,
            dst_stride,
            #[inline(always)]
            |src, rs, dst, ld| {
                let r0 = _mm256_loadu_si256(src as *const __m256i);
                let r1 = _mm256_loadu_si256(src.wrapping_offset(rs) as *const __m256i);
                let r2 = _mm256_loadu_si256(src.wrapping_offset(2 * rs) as *const __m256i);
                let r3 = _mm256_loadu_si256(src.wrapping_offset(3 * rs) as *const __m256i);

                let t0 = _mm256_unpacklo_epi64(r0, r1);
                let t1 = _mm256_unpackhi_epi64(r0, r1);
                let t2 = _mm256_unpacklo_epi64(r2, r3);
                let t3 = _mm256_unpackhi_epi64(r2, r3);

                _mm256_storeu_si256(dst as *mut __m256i, _mm256_permute2x128_si256(t0, t2, 0x20));
                _mm256_storeu_si256(
                    dst.add(ld) as *mut __m256i,
                    _mm256_permute2x128_si256(t1, t3, 0x20),
                );
                _mm256_storeu_si256(
                    dst.add(2 * ld) as *mut __m256i,
                    _mm256_permute2x128_si256(t0, t2, 0x31),
                );
                _mm256_storeu_si256(
                    dst.add(3 * ld) as *mut __m256i,
                    _mm256_permute2x128_si256(t1, t3, 0x31),
                );
            },
        );
    }

    /// Packs and returns `true` if the element size, `MR`, and detected ISA suit the register
    /// transpose; returns `false` without touching `dst` otherwise.
    #[inline(always)]
    pub unsafe fn try_pack<T: Copy, const N: usize, const MR: usize>(
        m: usize,
        k: usize,
        dst: *mut T,
        src: *const T,
        src_rs: isize,
        dst_stride: usize,
    ) -> bool {
        match core::mem::size_of::<T>() {
            4 => {
                if MR.is_multiple_of(8) && crate::feature_detected!("avx2") {
                    pack_avx2_u32::<T, N, MR>(m, k, dst, src, src_rs, dst_stride);
                    true
                } else if MR.is_multiple_of(4) && crate::feature_detected!("sse2") {
                    pack_sse2_u32::<T, N, MR>(m, k, dst, src, src_rs, dst_stride);
                    true
                } else {
                    false
                }
            }
            8 if MR.is_multiple_of(4) && crate::feature_detected!("avx2") => {
                pack_avx2_u64::<T, N, MR>(m, k, dst, src, src_rs, dst_stride);
                true
            }
            _ => false,
        }
    }
}

/// # Safety
///
/// `src` must be readable as an `n x k` matrix with element strides `src_cs` (columns) and
/// `src_rs` (depth), `dst` must be writable for `ceil(n / NR)` panels of `dst_stride` elements
/// each with `dst_stride >= NR * k`, and `src` and `dst` must not overlap.
// Kernel ABI: the pointer/stride arguments mirror the matrix layout; a struct would change the
// call ABI of every kernel entry point.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub unsafe fn pack_rhs<T: Copy, const N: usize, const NR: usize, S: Simd>(
    _: S,
    n: usize,
    k: usize,
    dst: crate::Ptr<T>,
    src: crate::Ptr<T>,
    src_cs: isize,
    src_rs: isize,
    dst_stride: usize,
) {
    let dst = dst.0;
    let src = src.0;
    S::vectorize(
        #[inline(always)]
        || pack_generic::<T, N, NR>(n, k, dst, src, src_rs, src_cs, dst_stride),
    );
}

mod pack_sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for crate::gemm::c32 {}
    impl Sealed for crate::gemm::c64 {}
    #[cfg(feature = "f16")]
    impl Sealed for half::f16 {}
}

#[doc(hidden)]
pub trait PackOperand<T>: pack_sealed::Sealed + Copy + Send + Sync + 'static {
    // INVARIANT: this is the existing packer ABI; identity and converting packers must share
    // the same argument order so the blocked driver makes no per-call dispatch decision.
    #[allow(clippy::too_many_arguments)]
    unsafe fn pack_lhs<S: Simd, const N: usize, const MR: usize>(
        simd: S,
        m: usize,
        k: usize,
        dst: crate::Ptr<T>,
        src: crate::Ptr<Self>,
        src_cs: isize,
        src_rs: isize,
        dst_stride: usize,
    );

    // INVARIANT: this is the existing packer ABI; identity and converting packers must share
    // the same argument order so the blocked driver makes no per-call dispatch decision.
    #[allow(clippy::too_many_arguments)]
    unsafe fn pack_rhs<S: Simd, const N: usize, const NR: usize>(
        simd: S,
        n: usize,
        k: usize,
        dst: crate::Ptr<T>,
        src: crate::Ptr<Self>,
        src_cs: isize,
        src_rs: isize,
        dst_stride: usize,
    );
}

macro_rules! impl_pack_operand_identity {
    ($($ty:ty),* $(,)?) => {
        $(
            impl PackOperand<$ty> for $ty {
                #[inline(always)]
                unsafe fn pack_lhs<S: Simd, const N: usize, const MR: usize>(
                    simd: S,
                    m: usize,
                    k: usize,
                    dst: crate::Ptr<$ty>,
                    src: crate::Ptr<Self>,
                    src_cs: isize,
                    src_rs: isize,
                    dst_stride: usize,
                ) {
                    unsafe {
                        self::pack_lhs::<$ty, N, MR, S>(
                            simd, m, k, dst, src, src_cs, src_rs, dst_stride,
                        )
                    }
                }

                #[inline(always)]
                unsafe fn pack_rhs<S: Simd, const N: usize, const NR: usize>(
                    simd: S,
                    n: usize,
                    k: usize,
                    dst: crate::Ptr<$ty>,
                    src: crate::Ptr<Self>,
                    src_cs: isize,
                    src_rs: isize,
                    dst_stride: usize,
                ) {
                    unsafe {
                        self::pack_rhs::<$ty, N, NR, S>(
                            simd, n, k, dst, src, src_cs, src_rs, dst_stride,
                        )
                    }
                }
            }
        )*
    };
}

impl_pack_operand_identity!(f32, f64, crate::gemm::c32, crate::gemm::c64);
#[cfg(feature = "f16")]
impl_pack_operand_identity!(half::f16);

#[inline(always)]
unsafe fn pack_convert_inner_loop<Src: Copy + Into<T>, T: Copy, const DST_WIDTH: usize>(
    mut dst: *mut T,
    mut src: *const Src,
    src_rs: isize,
    src_cs: isize,
    src_width: usize,
    k: usize,
) {
    for _ in 0..k {
        for j in 0..src_width {
            *dst.add(j) = (*src.offset(j as isize * src_rs)).into();
        }
        quick_zero::<T>(core::slice::from_raw_parts_mut(
            dst.add(src_width) as _,
            DST_WIDTH - src_width,
        ));
        src = src.wrapping_offset(src_cs);
        dst = dst.add(DST_WIDTH);
    }
}

#[inline(always)]
unsafe fn pack_convert<Src: Copy + Into<T>, T: Copy, const DST_WIDTH: usize>(
    m: usize,
    k: usize,
    mut dst: *mut T,
    mut src: *const Src,
    src_cs: isize,
    src_rs: isize,
    dst_stride: usize,
) {
    let m_width = m / DST_WIDTH * DST_WIDTH;
    let mut i = 0;
    while i < m_width {
        pack_convert_inner_loop::<Src, T, DST_WIDTH>(dst, src, src_rs, src_cs, DST_WIDTH, k);
        src = src.wrapping_offset(src_rs * DST_WIDTH as isize);
        dst = dst.add(dst_stride);
        i += DST_WIDTH;
    }
    if i < m {
        pack_convert_inner_loop::<Src, T, DST_WIDTH>(dst, src, src_rs, src_cs, m - i, k);
    }
}

macro_rules! impl_pack_convert {
    ($src:ty => $dst:ty) => {
        impl PackOperand<$dst> for $src {
            #[inline(never)]
            unsafe fn pack_lhs<S: Simd, const N: usize, const MR: usize>(
                _: S,
                m: usize,
                k: usize,
                dst: crate::Ptr<$dst>,
                src: crate::Ptr<Self>,
                src_cs: isize,
                src_rs: isize,
                dst_stride: usize,
            ) {
                let dst = dst.0;
                let src = src.0;
                S::vectorize(
                    #[inline(always)]
                    || pack_convert::<Self, $dst, MR>(m, k, dst, src, src_cs, src_rs, dst_stride),
                );
            }

            #[inline(never)]
            unsafe fn pack_rhs<S: Simd, const N: usize, const NR: usize>(
                _: S,
                n: usize,
                k: usize,
                dst: crate::Ptr<$dst>,
                src: crate::Ptr<Self>,
                src_cs: isize,
                src_rs: isize,
                dst_stride: usize,
            ) {
                let dst = dst.0;
                let src = src.0;
                // Depth advances by src_rs; lanes within a packed row advance by src_cs.
                S::vectorize(
                    #[inline(always)]
                    || pack_convert::<Self, $dst, NR>(n, k, dst, src, src_rs, src_cs, dst_stride),
                );
            }
        }
    };
}

impl_pack_convert!(f32 => f64);
impl_pack_convert!(f64 => crate::gemm::c64);

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use crate::simd::Scalar;

    #[test]
    fn real_rhs_promotes_exactly_to_complex_panels() {
        use crate::{gemm::c64, Ptr};
        let src = [f64::MIN_POSITIVE, f64::MAX, -0.0, -f64::MAX];
        let guard = c64::new(11.0, 22.0);
        let mut dst = [guard; 7];
        unsafe {
            <f64 as PackOperand<c64>>::pack_rhs::<Scalar, 1, 3>(
                Scalar,
                2,
                2,
                Ptr(dst.as_mut_ptr()),
                Ptr(src.as_ptr().add(1).cast_mut()),
                -1,
                2,
                6,
            );
        }
        for (got, want) in dst[..6]
            .iter()
            .zip([src[1], src[0], 0.0, src[3], src[2], 0.0])
        {
            assert_eq!(got.re.to_bits(), want.to_bits());
            assert_eq!(got.im.to_bits(), 0.0_f64.to_bits());
        }
        assert_eq!(dst[6], guard);
    }

    /// `pack_lhs` (which takes the NEON transposing path on aarch64 when it applies) must write
    /// the same bytes as the scalar `pack_generic` in every element the packed panels define and
    /// in the gaps between panels. The padding lanes of a short last panel are the one exception:
    /// the scalar path zeroes them in some branches and leaves them unwritten in others (`src_width
    /// == N`), and the microkernel discards them either way, so they are masked out here.
    fn check<T: Copy, const N: usize, const MR: usize>(fill: impl Fn(usize) -> T) {
        for &m in &[1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 128] {
            for &k in &[1usize, 2, 3, 4, 5, 7, 8, 9, 31, 64, 65, 784] {
                for &rs in &[2isize, 3, 17, 784, -5, -784] {
                    let span = (m - 1) * rs.unsigned_abs() + k + 4;
                    let buf: Vec<T> = (0..span).map(&fill).collect();
                    // the origin is the lowest-addressed row so a negative stride stays inside
                    let origin = if rs < 0 {
                        (m - 1) * rs.unsigned_abs()
                    } else {
                        0
                    };
                    let src = unsafe { buf.as_ptr().add(origin) };
                    let panels = m.div_ceil(MR);
                    let dst_stride = k * MR + 3 * MR; // a gap after every panel
                    let len = panels * dst_stride + MR;
                    let poison = vec![0xA5u8; len * core::mem::size_of::<T>()];
                    let mut want = poison.clone();
                    let mut got = poison.clone();
                    unsafe {
                        pack_generic::<T, N, MR>(
                            m,
                            k,
                            want.as_mut_ptr() as *mut T,
                            src,
                            1,
                            rs,
                            dst_stride,
                        );
                        pack_lhs::<T, N, MR, Scalar>(
                            Scalar,
                            m,
                            k,
                            crate::Ptr(got.as_mut_ptr() as *mut T),
                            crate::Ptr(src as *mut T),
                            1,
                            rs,
                            dst_stride,
                        );
                    }
                    let sz = core::mem::size_of::<T>();
                    for p in 0..panels {
                        for t in 0..k {
                            for r in 0..MR {
                                if p * MR + r >= m {
                                    let at = (p * dst_stride + t * MR + r) * sz;
                                    got[at..at + sz].fill(0xA5);
                                    want[at..at + sz].fill(0xA5);
                                }
                            }
                        }
                    }
                    assert_eq!(
                        got,
                        want,
                        "m={m} k={k} rs={rs} MR={MR} size={}",
                        core::mem::size_of::<T>()
                    );
                }
            }
        }
    }

    #[test]
    fn strided_lhs_pack_is_byte_identical_to_the_scalar_pack() {
        let f32s = |i: usize| f32::from_bits(0x3f00_0000 ^ (i as u32).wrapping_mul(2654435761));
        let f64s = |i: usize| {
            f64::from_bits(0x3fe0_0000_0000_0000 ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        };
        check::<f32, 4, 4>(f32s);
        check::<f32, 4, 8>(f32s);
        check::<f32, 4, 12>(f32s);
        check::<f32, 4, 16>(f32s);
        check::<f32, 8, 32>(f32s);
        check::<f32, 4, 10>(f32s); // MR % 4 != 0: scalar fallback
        check::<f64, 2, 4>(f64s);
        check::<f64, 4, 8>(f64s);
        check::<f64, 8, 24>(f64s);
        check::<f64, 2, 6>(f64s); // MR % 4 != 0: scalar fallback
        check::<crate::gemm::c32, 2, 4>(|i| crate::gemm::c32 {
            re: f32s(i),
            im: f32s(i + 1),
        });
        check::<crate::gemm::c32, 4, 8>(|i| crate::gemm::c32 {
            re: f32s(i),
            im: f32s(i + 1),
        });
        check::<crate::gemm::c32, 8, 16>(|i| crate::gemm::c32 {
            re: f32s(i),
            im: f32s(i + 1),
        });
        check::<crate::gemm::c64, 1, 2>(|i| crate::gemm::c64 {
            re: f64s(i),
            im: f64s(i + 1),
        });
    }
}
