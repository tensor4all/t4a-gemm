pub mod scalar {
    pub mod f32 {
        type T = f32;
        const N: usize = 1;
        type Pack = [T; N];

        #[inline(always)]
        unsafe fn splat(value: T) -> Pack {
            [value]
        }

        #[inline(always)]
        unsafe fn mul(lhs: Pack, rhs: Pack) -> Pack {
            [lhs[0] * rhs[0]]
        }

        #[inline(always)]
        unsafe fn add(lhs: Pack, rhs: Pack) -> Pack {
            [lhs[0] + rhs[0]]
        }

        #[inline(always)]
        unsafe fn mul_add(a: Pack, b: Pack, c: Pack) -> Pack {
            add(mul(a, b), c)
        }

        #[inline(always)]
        /// # Safety
        ///
        /// No additional preconditions: this helper performs only scalar arithmetic and is kept
        /// `unsafe` to match the microkernel ABI.
        pub unsafe fn scalar_mul(lhs: T, rhs: T) -> T {
            lhs * rhs
        }

        #[inline(always)]
        /// # Safety
        ///
        /// No additional preconditions: this helper performs only scalar arithmetic and is kept
        /// `unsafe` to match the microkernel ABI.
        pub unsafe fn scalar_add(lhs: T, rhs: T) -> T {
            lhs + rhs
        }

        #[inline(always)]
        /// # Safety
        ///
        /// No additional preconditions: this helper performs only scalar arithmetic and is kept
        /// `unsafe` to match the microkernel ABI.
        pub unsafe fn scalar_mul_add(a: T, b: T, c: T) -> T {
            a * b + c
        }

        microkernel!(, 2, x1x1, 1, 1);
        microkernel!(, 2, x1x2, 1, 2);
        microkernel!(, 2, x1x3, 1, 3);
        microkernel!(, 2, x1x4, 1, 4);

        microkernel!(, 2, x2x1, 2, 1);
        microkernel!(, 2, x2x2, 2, 2);
        microkernel!(, 2, x2x3, 2, 3);
        microkernel!(, 2, x2x4, 2, 4);

        microkernel_fn_array! {
            [x1x1, x1x2, x1x3, x1x4,],
            [x2x1, x2x2, x2x3, x2x4,],
        }

        pub const H_M: usize = 0;
        pub const H_N: usize = 0;
        pub const H_UKR: [[gemm_common::microkernel::HMicroKernelFn<T>; H_N]; H_M] = [];
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub mod fma {
    pub mod f32 {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;
        use core::mem::transmute;

        use gemm_common::pulp::u32x8;

        type T = f32;
        const N: usize = 8;
        type Pack = [T; N];

        #[inline(always)]
        unsafe fn splat(value: T) -> Pack {
            transmute(_mm256_set1_ps(value))
        }

        #[inline(always)]
        unsafe fn mul(lhs: Pack, rhs: Pack) -> Pack {
            transmute(_mm256_mul_ps(
                transmute::<[f32; 8], __m256>(lhs),
                transmute::<[f32; 8], __m256>(rhs),
            ))
        }

        #[inline(always)]
        unsafe fn add(lhs: Pack, rhs: Pack) -> Pack {
            transmute(_mm256_add_ps(
                transmute::<[f32; 8], __m256>(lhs),
                transmute::<[f32; 8], __m256>(rhs),
            ))
        }

        #[inline(always)]
        unsafe fn mul_add(a: Pack, b: Pack, c: Pack) -> Pack {
            transmute(_mm256_fmadd_ps(
                transmute::<[f32; 8], __m256>(a),
                transmute::<[f32; 8], __m256>(b),
                transmute::<[f32; 8], __m256>(c),
            ))
        }

        #[inline(always)]
        /// # Safety
        ///
        /// No additional preconditions: this helper performs only scalar arithmetic and is kept
        /// `unsafe` to match the microkernel ABI.
        pub unsafe fn scalar_mul(lhs: T, rhs: T) -> T {
            lhs * rhs
        }

        #[inline(always)]
        /// # Safety
        ///
        /// No additional preconditions: this helper performs only scalar arithmetic and is kept
        /// `unsafe` to match the microkernel ABI.
        pub unsafe fn scalar_add(lhs: T, rhs: T) -> T {
            lhs + rhs
        }

        #[inline(always)]
        /// # Safety
        ///
        /// No additional preconditions: this helper performs only scalar arithmetic and is kept
        /// `unsafe` to match the microkernel ABI.
        pub unsafe fn scalar_mul_add(a: T, b: T, c: T) -> T {
            gemm_common::simd::v3_fmaf(a, b, c)
        }

        static U32_MASKS: [u32x8; 9] = [
            u32x8(0, 0, 0, 0, 0, 0, 0, 0),
            u32x8(!0, 0, 0, 0, 0, 0, 0, 0),
            u32x8(!0, !0, 0, 0, 0, 0, 0, 0),
            u32x8(!0, !0, !0, 0, 0, 0, 0, 0),
            u32x8(!0, !0, !0, !0, 0, 0, 0, 0),
            u32x8(!0, !0, !0, !0, !0, 0, 0, 0),
            u32x8(!0, !0, !0, !0, !0, !0, 0, 0),
            u32x8(!0, !0, !0, !0, !0, !0, !0, 0),
            u32x8(!0, !0, !0, !0, !0, !0, !0, !0),
        ];

        #[inline(always)]
        /// # Safety
        ///
        /// `ptr` must be valid for reading `len` elements with `len <= N`, and the caller must
        /// have the target features required by the `fma` module (AVX/FMA) enabled.
        pub unsafe fn partial_load(ptr: *const T, len: usize) -> [T; N] {
            transmute(_mm256_maskload_ps(
                ptr,
                transmute::<gemm_common::pulp::u32x8, __m256i>(*(U32_MASKS.as_ptr().add(len))),
            ))
        }

        #[inline(always)]
        /// # Safety
        ///
        /// The caller must have the target features required by the `fma` module (AVX/FMA)
        /// enabled.
        pub unsafe fn reduce_sum(x: [T; N]) -> T {
            let x: __m256 = transmute(x);
            // a0 a1 a2 a3
            let x = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps::<1>(x));

            // a2 a3 a2 a3
            let hi = _mm_movehl_ps(x, x);

            // a0+a2 a1+a3 _ _
            let r0 = _mm_add_ps(x, hi);
            // a1+a3 a2+a1 _ _
            let r0_shuffled = _mm_shuffle_ps::<0b0001>(r0, r0);

            let r = _mm_add_ss(r0, r0_shuffled);

            _mm_cvtss_f32(r)
        }

        microkernel!(["fma"], 2, x1x1, 1, 1);
        microkernel!(["fma"], 2, x1x2, 1, 2);
        microkernel!(["fma"], 2, x1x3, 1, 3);
        microkernel!(["fma"], 2, x1x4, 1, 4);
        microkernel!(["fma"], 2, x1x5, 1, 5);
        microkernel!(["fma"], 2, x1x6, 1, 6);

        microkernel!(["fma"], 2, x2x1, 2, 1);
        microkernel!(["fma"], 2, x2x2, 2, 2);
        microkernel!(["fma"], 2, x2x3, 2, 3);
        microkernel!(["fma"], 2, x2x4, 2, 4);
        microkernel!(["fma"], 2, x2x5, 2, 5);
        microkernel!(["fma"], 2, x2x6, 2, 6);

        microkernel_fn_array! {
            [x1x1, x1x2, x1x3, x1x4, x1x5, x1x6,],
            [x2x1, x2x2, x2x3, x2x4, x2x5, x2x6,],
        }

        horizontal_kernel!(["fma"], hx1x1, 1, 1);
        horizontal_kernel!(["fma"], hx1x2, 1, 2);
        horizontal_kernel!(["fma"], hx2x1, 2, 1);
        horizontal_kernel!(["fma"], hx2x2, 2, 2);
        hmicrokernel_fn_array! {
            [hx1x1, hx1x2,],
            [hx2x1, hx2x2,],
        }
    }
}

#[cfg(all(feature = "x86-v4", any(target_arch = "x86", target_arch = "x86_64")))]
pub mod avx512f {
    pub mod f32 {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;
        use core::mem::transmute;

        type T = f32;
        const N: usize = 16;
        type Pack = [T; N];

        #[inline(always)]
        unsafe fn splat(value: T) -> Pack {
            transmute(_mm512_set1_ps(value))
        }

        #[inline(always)]
        unsafe fn mul(lhs: Pack, rhs: Pack) -> Pack {
            transmute(_mm512_mul_ps(transmute(lhs), transmute(rhs)))
        }

        #[inline(always)]
        unsafe fn add(lhs: Pack, rhs: Pack) -> Pack {
            transmute(_mm512_add_ps(transmute(lhs), transmute(rhs)))
        }

        #[inline(always)]
        unsafe fn mul_add(a: Pack, b: Pack, c: Pack) -> Pack {
            transmute(_mm512_fmadd_ps(transmute(a), transmute(b), transmute(c)))
        }

        #[inline(always)]
        pub unsafe fn scalar_mul(lhs: T, rhs: T) -> T {
            lhs * rhs
        }

        #[inline(always)]
        pub unsafe fn scalar_add(lhs: T, rhs: T) -> T {
            lhs + rhs
        }

        #[inline(always)]
        pub unsafe fn scalar_mul_add(a: T, b: T, c: T) -> T {
            gemm_common::simd::v3_fmaf(a, b, c)
        }

        static U32_MASKS: [u16; 17] = [
            0b0000000000000000,
            0b0000000000000001,
            0b0000000000000011,
            0b0000000000000111,
            0b0000000000001111,
            0b0000000000011111,
            0b0000000000111111,
            0b0000000001111111,
            0b0000000011111111,
            0b0000000111111111,
            0b0000001111111111,
            0b0000011111111111,
            0b0000111111111111,
            0b0001111111111111,
            0b0011111111111111,
            0b0111111111111111,
            0b1111111111111111,
        ];

        #[inline(always)]
        pub unsafe fn partial_load(ptr: *const T, len: usize) -> [T; N] {
            transmute(_mm512_maskz_loadu_ps(
                transmute(*(U32_MASKS.as_ptr().add(len))),
                ptr,
            ))
        }

        #[inline(always)]
        pub unsafe fn reduce_sum(x: [T; N]) -> T {
            let x = transmute(x);

            let x = _mm256_add_ps(
                _mm512_castps512_ps256(x),
                transmute(_mm512_extractf64x4_pd::<1>(transmute(x))),
            );

            // a0 a1 a2 a3
            let x = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps::<1>(x));

            // a2 a3 a2 a3
            let hi = _mm_movehl_ps(x, x);

            // a0+a2 a1+a3 _ _
            let r0 = _mm_add_ps(x, hi);
            // a1+a3 a2+a1 _ _
            let r0_shuffled = _mm_shuffle_ps::<0b0001>(r0, r0);

            let r = _mm_add_ss(r0, r0_shuffled);

            _mm_cvtss_f32(r)
        }

        microkernel!(["avx512f"], 4, x1x1, 1, 1);
        microkernel!(["avx512f"], 4, x1x2, 1, 2);
        microkernel!(["avx512f"], 4, x1x3, 1, 3);
        microkernel!(["avx512f"], 4, x1x4, 1, 4);
        microkernel!(["avx512f"], 4, x1x5, 1, 5);
        microkernel!(["avx512f"], 4, x1x6, 1, 6);

        microkernel!(["avx512f"], 4, x2x1, 2, 1);
        microkernel!(["avx512f"], 4, x2x2, 2, 2);
        microkernel!(["avx512f"], 4, x2x3, 2, 3);
        microkernel!(["avx512f"], 4, x2x4, 2, 4);
        microkernel!(["avx512f"], 4, x2x5, 2, 5);
        microkernel!(["avx512f"], 4, x2x6, 2, 6);

        microkernel!(["avx512f"], 4, x3x1, 3, 1);
        microkernel!(["avx512f"], 4, x3x2, 3, 2);
        microkernel!(["avx512f"], 4, x3x3, 3, 3);
        microkernel!(["avx512f"], 4, x3x4, 3, 4);
        microkernel!(["avx512f"], 4, x3x5, 3, 5);
        microkernel!(["avx512f"], 4, x3x6, 3, 6);

        microkernel!(["avx512f"], 4, x4x1, 4, 1);
        microkernel!(["avx512f"], 4, x4x2, 4, 2);
        microkernel!(["avx512f"], 4, x4x3, 4, 3);
        microkernel!(["avx512f"], 4, x4x4, 4, 4);
        microkernel!(["avx512f"], 4, x4x5, 4, 5);
        microkernel!(["avx512f"], 4, x4x6, 4, 6);

        microkernel_fn_array! {
            [x1x1, x1x2, x1x3, x1x4, x1x5, x1x6,],
            [x2x1, x2x2, x2x3, x2x4, x2x5, x2x6,],
            [x3x1, x3x2, x3x3, x3x4, x3x5, x3x6,],
            [x4x1, x4x2, x4x3, x4x4, x4x5, x4x6,],
        }

        horizontal_kernel!(["avx512f"], hx1x1, 1, 1);
        horizontal_kernel!(["avx512f"], hx1x2, 1, 2);
        horizontal_kernel!(["avx512f"], hx1x3, 1, 3);
        horizontal_kernel!(["avx512f"], hx1x4, 1, 4);
        horizontal_kernel!(["avx512f"], hx2x1, 2, 1);
        horizontal_kernel!(["avx512f"], hx2x2, 2, 2);
        horizontal_kernel!(["avx512f"], hx2x3, 2, 3);
        horizontal_kernel!(["avx512f"], hx2x4, 2, 4);
        horizontal_kernel!(["avx512f"], hx3x1, 3, 1);
        horizontal_kernel!(["avx512f"], hx3x2, 3, 2);
        horizontal_kernel!(["avx512f"], hx3x3, 3, 3);
        horizontal_kernel!(["avx512f"], hx3x4, 3, 4);
        horizontal_kernel!(["avx512f"], hx4x1, 4, 1);
        horizontal_kernel!(["avx512f"], hx4x2, 4, 2);
        horizontal_kernel!(["avx512f"], hx4x3, 4, 3);
        horizontal_kernel!(["avx512f"], hx4x4, 4, 4);
        hmicrokernel_fn_array! {
            [hx1x1, hx1x2, hx1x3, hx1x4,],
            [hx2x1, hx2x2, hx2x3, hx2x4,],
            [hx3x1, hx3x2, hx3x3, hx3x4,],
            [hx4x1, hx4x2, hx4x3, hx4x4,],
        }
    }
}

#[allow(dead_code)]
mod v128_common {
    pub mod f32 {
        pub type T = f32;
        pub const N: usize = 4;
        pub type Pack = [T; N];

        #[inline(always)]
        pub unsafe fn splat(value: T) -> Pack {
            [value, value, value, value]
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub mod neon {
    pub mod f32 {
        use super::super::v128_common::f32::*;
        use core::arch::aarch64::*;
        use core::mem::transmute;

        #[cfg(miri)]
        unsafe fn vfmaq_f32(c: float32x4_t, a: float32x4_t, b: float32x4_t) -> float32x4_t {
            let c: [f32; 4] = transmute(c);
            let a: [f32; 4] = transmute(a);
            let b: [f32; 4] = transmute(b);

            transmute([
                f32::mul_add(a[0], b[0], c[0]),
                f32::mul_add(a[1], b[1], c[1]),
                f32::mul_add(a[2], b[2], c[2]),
                f32::mul_add(a[3], b[3], c[3]),
            ])
        }

        #[inline(always)]
        /// # Safety
        ///
        /// The caller must have the target features required by the `neon` module enabled.
        pub unsafe fn mul(lhs: Pack, rhs: Pack) -> Pack {
            transmute(vmulq_f32(
                transmute::<[f32; 4], float32x4_t>(lhs),
                transmute::<[f32; 4], float32x4_t>(rhs),
            ))
        }

        #[inline(always)]
        /// # Safety
        ///
        /// The caller must have the target features required by the `neon` module enabled.
        pub unsafe fn add(lhs: Pack, rhs: Pack) -> Pack {
            transmute(vaddq_f32(
                transmute::<[f32; 4], float32x4_t>(lhs),
                transmute::<[f32; 4], float32x4_t>(rhs),
            ))
        }

        #[inline(always)]
        /// # Safety
        ///
        /// The caller must have the target features required by the `neon` module enabled.
        pub unsafe fn mul_add(a: Pack, b: Pack, c: Pack) -> Pack {
            transmute(vfmaq_f32(
                transmute::<[f32; 4], float32x4_t>(c),
                transmute::<[f32; 4], float32x4_t>(a),
                transmute::<[f32; 4], float32x4_t>(b),
            ))
        }

        #[inline(always)]
        /// # Safety
        ///
        /// The caller must have the target features required by the `neon` module enabled, and
        /// `LANE` must be a valid lane index.
        pub unsafe fn mul_add_lane<const LANE: i32>(a: Pack, b: Pack, c: Pack) -> Pack {
            transmute(vfmaq_laneq_f32::<LANE>(
                transmute::<[f32; 4], float32x4_t>(c),
                transmute::<[f32; 4], float32x4_t>(a),
                transmute::<[f32; 4], float32x4_t>(b),
            ))
        }

        #[inline(always)]
        /// # Safety
        ///
        /// No additional preconditions: this helper performs only scalar arithmetic and is kept
        /// `unsafe` to match the microkernel ABI.
        pub unsafe fn scalar_mul(lhs: T, rhs: T) -> T {
            lhs * rhs
        }

        #[inline(always)]
        /// # Safety
        ///
        /// No additional preconditions: this helper performs only scalar arithmetic and is kept
        /// `unsafe` to match the microkernel ABI.
        pub unsafe fn scalar_add(lhs: T, rhs: T) -> T {
            lhs + rhs
        }

        #[inline(always)]
        /// # Safety
        ///
        /// No additional preconditions: this helper performs only scalar arithmetic and is kept
        /// `unsafe` to match the microkernel ABI.
        pub unsafe fn scalar_mul_add(a: T, b: T, c: T) -> T {
            gemm_common::simd::neon_fmaf(a, b, c)
        }

        #[inline(always)]
        /// # Safety
        ///
        /// `MR_DIV_N` must be in `1..=4`, `dst` must be valid for writing `MR_DIV_N` packs,
        /// `ptr` must be valid for reading `MR_DIV_N * N` elements, and the caller must have the
        /// target features required by the `neon` module enabled.
        pub unsafe fn load<const MR_DIV_N: usize>(dst: *mut Pack, ptr: *const f32) {
            match MR_DIV_N {
                1 => {
                    *(dst as *mut [Pack; 1]) =
                        transmute::<float32x4_t, [[f32; 4]; 1]>(vld1q_f32(ptr))
                }
                2 => {
                    *(dst as *mut [Pack; 2]) =
                        transmute::<float32x4x2_t, [[f32; 4]; 2]>(vld1q_f32_x2(ptr))
                }
                3 => {
                    *(dst as *mut [Pack; 3]) =
                        transmute::<float32x4x3_t, [[f32; 4]; 3]>(vld1q_f32_x3(ptr))
                }
                4 => {
                    *(dst as *mut [Pack; 4]) =
                        transmute::<float32x4x4_t, [[f32; 4]; 4]>(vld1q_f32_x4(ptr))
                }
                _ => unreachable!(),
            }
        }

        microkernel!(["neon"], 4, x1x1, 1, 1);
        microkernel!(["neon"], 4, x1x2, 1, 2);
        microkernel!(["neon"], 4, x1x3, 1, 3);
        microkernel!(["neon"], 4, x1x4, 1, 4, 1, 4);

        microkernel!(["neon"], 4, x2x1, 2, 1);
        microkernel!(["neon"], 4, x2x2, 2, 2);
        microkernel!(["neon"], 4, x2x3, 2, 3);
        microkernel!(["neon"], 4, x2x4, 2, 4, 1, 4);

        microkernel!(["neon"], 4, x3x1, 3, 1);
        microkernel!(["neon"], 4, x3x2, 3, 2);
        microkernel!(["neon"], 4, x3x3, 3, 3);
        microkernel!(["neon"], 4, x3x4, 3, 4, 1, 4);

        microkernel!(["neon"], 4, x4x1, 4, 1);
        microkernel!(["neon"], 4, x4x2, 4, 2);
        microkernel!(["neon"], 4, x4x3, 4, 3);
        microkernel!(["neon"], 4, x4x4, 4, 4, 1, 4);

        microkernel_fn_array! {
            [x1x1, x1x2, x1x3, x1x4, ],
            [x2x1, x2x2, x2x3, x2x4, ],
            [x3x1, x3x2, x3x3, x3x4, ],
            [x4x1, x4x2, x4x3, x4x4, ],
        }

        pub const H_M: usize = 0;
        pub const H_N: usize = 0;
        pub const H_UKR: [[gemm_common::microkernel::HMicroKernelFn<T>; H_N]; H_M] = [];
    }
}

#[cfg(target_arch = "aarch64")]
pub mod amx {
    pub mod f32 {
        pub type T = f32;
        pub const N: usize = 16;

        #[inline(always)]
        /// # Safety
        ///
        /// No additional preconditions: this helper performs only scalar arithmetic and is kept
        /// `unsafe` to match the microkernel ABI.
        pub unsafe fn scalar_mul(lhs: T, rhs: T) -> T {
            lhs * rhs
        }

        #[inline(always)]
        /// # Safety
        ///
        /// No additional preconditions: this helper performs only scalar arithmetic and is kept
        /// `unsafe` to match the microkernel ABI.
        pub unsafe fn scalar_add(lhs: T, rhs: T) -> T {
            lhs + rhs
        }

        #[inline(always)]
        /// # Safety
        ///
        /// No additional preconditions: this helper performs only scalar arithmetic and is kept
        /// `unsafe` to match the microkernel ABI.
        pub unsafe fn scalar_mul_add(a: T, b: T, c: T) -> T {
            gemm_common::simd::neon_fmaf(a, b, c)
        }

        microkernel_amx!(f32, ["neon"], 4, x1x16, 1, 16, 1, 16);
        microkernel_amx!(f32, ["neon"], 4, x1x32, 1, 32, 2, 16);
        microkernel_amx!(f32, ["neon"], 4, x2x16, 2, 16, 1, 16);
        microkernel_amx!(f32, ["neon"], 4, x2x32, 2, 32, 2, 16);

        microkernel_fn_array! {
            [
                x1x16,x1x16,x1x16,x1x16,x1x16,x1x16,x1x16,x1x16,x1x16,x1x16,x1x16,x1x16,x1x16,x1x16,x1x16,x1x16,
                x1x32,x1x32,x1x32,x1x32,x1x32,x1x32,x1x32,x1x32,x1x32,x1x32,x1x32,x1x32,x1x32,x1x32,x1x32,x1x32,
            ],
        }

        pub const H_M: usize = 0;
        pub const H_N: usize = 0;
        pub const H_UKR: [[gemm_common::microkernel::HMicroKernelFn<T>; H_N]; H_M] = [];
    }
}

#[cfg(target_arch = "wasm32")]
pub mod simd128 {
    pub mod f32 {
        use super::super::v128_common::f32::*;
        use core::arch::wasm32::*;
        use core::mem::transmute;

        #[inline(always)]
        pub unsafe fn mul(lhs: Pack, rhs: Pack) -> Pack {
            transmute(f32x4_mul(transmute(lhs), transmute(rhs)))
        }

        #[inline(always)]
        pub unsafe fn add(lhs: Pack, rhs: Pack) -> Pack {
            transmute(f32x4_add(transmute(lhs), transmute(rhs)))
        }

        #[inline(always)]
        pub unsafe fn mul_add(a: Pack, b: Pack, c: Pack) -> Pack {
            add(c, mul(a, b))
        }

        #[inline(always)]
        pub unsafe fn scalar_mul(lhs: T, rhs: T) -> T {
            lhs * rhs
        }

        #[inline(always)]
        pub unsafe fn scalar_add(lhs: T, rhs: T) -> T {
            lhs + rhs
        }

        #[inline(always)]
        pub unsafe fn scalar_mul_add(a: T, b: T, c: T) -> T {
            a * b + c
        }

        microkernel!(["simd128"], 2, x1x1, 1, 1);
        microkernel!(["simd128"], 2, x1x2, 1, 2);
        microkernel!(["simd128"], 2, x1x3, 1, 3);
        microkernel!(["simd128"], 2, x1x4, 1, 4);

        microkernel!(["simd128"], 2, x2x1, 2, 1);
        microkernel!(["simd128"], 2, x2x2, 2, 2);
        microkernel!(["simd128"], 2, x2x3, 2, 3);
        microkernel!(["simd128"], 2, x2x4, 2, 4);

        microkernel!(["simd128"], 2, x3x1, 3, 1);
        microkernel!(["simd128"], 2, x3x2, 3, 2);
        microkernel!(["simd128"], 2, x3x3, 3, 3);
        microkernel!(["simd128"], 2, x3x4, 3, 4);

        microkernel_fn_array! {
            [x1x1, x1x2, x1x3, x1x4,],
            [x2x1, x2x2, x2x3, x2x4,],
            [x3x1, x3x2, x3x3, x3x4,],
        }

        pub const H_M: usize = 0;
        pub const H_N: usize = 0;
        pub const H_UKR: [[gemm_common::microkernel::HMicroKernelFn<T>; H_N]; H_M] = [];
    }
}

/// Apple SME (`FEAT_SME` + `FEAT_SME_F32F32`) microkernel for `f32`.
///
/// Apple Silicon only: this module exists only under
/// `all(target_vendor = "apple", target_arch = "aarch64", feature = "apple-sme")`.
/// SME itself is an Armv9 feature, but only Apple's implementation (`svl == 64`,
/// macOS 26 or newer) has been validated here, so generic aarch64 (Linux) SME is
/// not supported.
///
/// Same shape as the `f64` one in `gemm-f64`: `MR = 16`, `NR = 64` (four `ZA32`
/// tiles), one `Z` register holds the 16 `f32` of a `ZA32` tile row, and the
/// kernel is a `global_asm!` function because `#[target_feature(enable = "sme")]`
/// and the SME intrinsics are still unstable (rust-lang/rust#150244).
///
/// The assembly is written with the SME/SVE mnemonics rather than `.inst`
/// instruction words: `.arch_extension sme` / `.arch_extension sme-f64f64` are
/// understood by the integrated assembler, so the encodings come from the
/// assembler instead of being transcribed by hand.
///
/// `SMSTART` switches to streaming SVE mode and `SMSTOP` switches back; macOS 26
/// saves `ZA` and the streaming mode state on a context switch, which is what
/// makes this safe to use from arbitrary threads.
#[cfg(all(
    target_arch = "aarch64",
    target_vendor = "apple",
    feature = "std",
    feature = "apple-sme"
))]
pub mod sme {
    pub mod f32 {
        pub type T = f32;

        /// `f32` lanes per `Z` register (as wide as one `ZA32` tile row).
        pub const N: usize = 16;
        /// `Z` register writes per microkernel row panel: `MR = MR_DIV_N * N = 16`.
        pub const MR_DIV_N: usize = 1;
        /// Columns per microkernel invocation: four `ZA32` tiles.
        pub const NR: usize = 64;

        const MR: usize = MR_DIV_N * N;

        pub const UKR: [[gemm_common::microkernel::MicroKernelFn<T>; NR]; MR_DIV_N] =
            [[ukernel; NR]; MR_DIV_N];

        pub const H_M: usize = 0;
        pub const H_N: usize = 0;
        pub const H_UKR: [[gemm_common::microkernel::HMicroKernelFn<T>; H_N]; H_M] = [];

        // The accumulator block: `accum[i + j * MR]` receives
        // `sum_kk lhs[kk * lhs_step + i] * rhs[kk * rhs_step + j]`, computed by four
        // `za32` outer products. One column of a `ZA32` tile is 16 contiguous `f32`,
        // which is exactly `MR`, so a column is spilled with a single `st1w` and the
        // spill pointer walks the accumulator block with a 64 byte stride.
        core::arch::global_asm!(
            r#"
            .arch_extension sme
            .text
            .globl  _t4a_gemm_f32_sme_ukr
            .p2align 4
            _t4a_gemm_f32_sme_ukr:
                // x0 = k, x1 = lhs, x2 = rhs, x3 = lhs_step, x4 = rhs_step, x5 = accum
                smstart
                zero {{za}}
                ptrue p0.s
                ptrue p1.s
            1:
                ldr     z0, [x1]
                ldr     z1, [x2]
                ldr     z2, [x2, #1, mul vl]
                ldr     z3, [x2, #2, mul vl]
                ldr     z4, [x2, #3, mul vl]
                fmopa   za0.s, p0/m, p1/m, z0.s, z1.s
                fmopa   za1.s, p0/m, p1/m, z0.s, z2.s
                fmopa   za2.s, p0/m, p1/m, z0.s, z3.s
                fmopa   za3.s, p0/m, p1/m, z0.s, z4.s
                add     x1, x1, x3
                add     x2, x2, x4
                subs    x0, x0, #1
                b.ne    1b
                // spill one column (= MR f32) at a time; x5 walks the tile,
                // x6 is the column stride, x7 counts the 16 columns, w12 is the slice
                mov     x6, #64
                mov     w12, #0
                mov     x7, #16
            2:
                st1w    {{za0v.s[w12, 0]}}, p0, [x5]
                add     x5, x5, x6
                add     w12, w12, #1
                subs    x7, x7, #1
                b.ne    2b
                mov     w12, #0
                mov     x7, #16
            3:
                st1w    {{za1v.s[w12, 0]}}, p0, [x5]
                add     x5, x5, x6
                add     w12, w12, #1
                subs    x7, x7, #1
                b.ne    3b
                mov     w12, #0
                mov     x7, #16
            4:
                st1w    {{za2v.s[w12, 0]}}, p0, [x5]
                add     x5, x5, x6
                add     w12, w12, #1
                subs    x7, x7, #1
                b.ne    4b
                mov     w12, #0
                mov     x7, #16
            5:
                st1w    {{za3v.s[w12, 0]}}, p0, [x5]
                add     x5, x5, x6
                add     w12, w12, #1
                subs    x7, x7, #1
                b.ne    5b
                smstop
                ret
            "#
        );

        extern "C" {
            /// Computes the `MR x NR` accumulator block into `accum`.
            fn t4a_gemm_f32_sme_ukr(
                k: usize,
                lhs: *const T,
                rhs: *const T,
                lhs_step: usize,
                rhs_step: usize,
                accum: *mut T,
            );
        }

        /// `dst := alpha * dst + beta * (lhs * rhs)` for a `MR x NR` block.
        ///
        /// `n` may be anything in `1..=NR` and `m` anything in `1..=MR`; the
        /// dispatcher only passes the trailing partial panels and `pack_operands`
        /// zero-fills the padding, so the accumulators of the unused rows/columns are
        /// computed and spilled but never read back.
        ///
        /// # Safety
        ///
        /// The caller must ensure that `dst`, `packed_lhs`, and `packed_rhs` are valid for the
        /// accesses described above, that the dimensions and strides match the buffers, and that
        /// the CPU supports Apple SME (this kernel is only selected after feature detection).
        #[allow(clippy::too_many_arguments)] // fixed MicroKernelFn ABI
        pub unsafe fn ukernel(
            m: usize,
            n: usize,
            k: usize,
            dst: *mut T,
            packed_lhs: *const T,
            packed_rhs: *const T,
            dst_cs: isize,
            dst_rs: isize,
            lhs_cs: isize,
            rhs_rs: isize,
            rhs_cs: isize,
            alpha: T,
            beta: T,
            alpha_status: u8,
            _conj_dst: bool,
            _conj_lhs: bool,
            _conj_rhs: bool,
            _next_lhs: *const T,
        ) {
            debug_assert_eq!(rhs_cs, 1);

            let mut accum = [0.0 as T; MR * NR];

            // The callee clobbers the volatile SIMD registers (`z0`-`z4` alias
            // `v0`-`v4`, which the caller uses for `alpha`/`beta`), so the call goes
            // through `asm!` with an explicit clobber list instead of a plain
            // `extern "C"` call.
            core::arch::asm!(
                "bl {ukr}",
                ukr = sym t4a_gemm_f32_sme_ukr,
                inlateout("x0") k => _,
                in("x1") packed_lhs,
                in("x2") packed_rhs,
                in("x3") (lhs_cs * core::mem::size_of::<T>() as isize) as usize,
                in("x4") (rhs_rs * core::mem::size_of::<T>() as isize) as usize,
                in("x5") accum.as_mut_ptr(),
                out("z0") _,
                out("z1") _,
                out("z2") _,
                out("z3") _,
                out("z4") _,
                out("p0") _,
                out("p1") _,
                clobber_abi("C"),
            );

            // dst := alpha * dst + beta * accum
            match alpha_status {
                2 => {
                    for j in 0..n {
                        for i in 0..m {
                            let dst = dst.offset(i as isize * dst_rs + j as isize * dst_cs);
                            *dst = alpha * *dst + beta * accum[i + j * MR];
                        }
                    }
                }
                1 => {
                    for j in 0..n {
                        for i in 0..m {
                            let dst = dst.offset(i as isize * dst_rs + j as isize * dst_cs);
                            *dst += beta * accum[i + j * MR];
                        }
                    }
                }
                _ => {
                    for j in 0..n {
                        for i in 0..m {
                            let dst = dst.offset(i as isize * dst_rs + j as isize * dst_cs);
                            *dst = beta * accum[i + j * MR];
                        }
                    }
                }
            }
        }
    }
}
