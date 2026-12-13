//! The `c32` SME microkernel must not read the lhs past its last row.
//!
//! The complex SME kernel always loads `MR = 16` lhs rows per `k` step (two `Z`
//! registers of 8 interleaved complex values each), while the blocked driver hands it
//! the caller's lhs *unpacked* whenever the row panel is a multiple of the vector width
//! `N = 8` and the lhs is column major (`lhs_rs == 1`). A trailing row panel of
//! `m % 16 == 8` rows was therefore read 8 rows (64 bytes) too far on every `k`
//! step; on the last column that runs off the end of the lhs buffer.
//!
//! The lhs here ends exactly at a `PROT_NONE` guard page, which turns that over-read into
//! a deterministic crash.
#![cfg(all(target_arch = "aarch64", target_vendor = "apple"))]

use gemm_common::Parallelism;
use num_complex::Complex32;

const PROT_NONE: i32 = 0;
const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_PRIVATE: i32 = 0x0002;
const MAP_ANON: i32 = 0x1000;

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    fn munmap(addr: *mut u8, len: usize) -> i32;
}

/// `len` elements that end exactly at the start of an unmapped (`PROT_NONE`) page.
struct GuardedBuf {
    map: *mut u8,
    map_len: usize,
    data: *mut Complex32,
    len: usize,
}

impl GuardedBuf {
    fn new(len: usize) -> Self {
        let page = 16384usize;
        let bytes = len * core::mem::size_of::<Complex32>();
        let data_pages = bytes.div_ceil(page);
        let map_len = (data_pages + 1) * page;
        unsafe {
            let map = mmap(
                core::ptr::null_mut(),
                map_len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANON,
                -1,
                0,
            );
            assert!(!map.is_null() && map as isize != -1, "mmap failed");
            let guard = map.add(data_pages * page);
            assert_eq!(mprotect(guard, page, PROT_NONE), 0, "mprotect failed");
            let data = guard.sub(bytes) as *mut Complex32;
            Self {
                map,
                map_len,
                data,
                len,
            }
        }
    }

    fn as_mut_slice(&mut self) -> &mut [Complex32] {
        unsafe { core::slice::from_raw_parts_mut(self.data, self.len) }
    }
}

impl Drop for GuardedBuf {
    fn drop(&mut self) {
        unsafe {
            munmap(self.map, self.map_len);
        }
    }
}

fn val(i: usize) -> Complex32 {
    Complex32::new((i % 17) as f32 / 8.0 - 1.0, (i % 11) as f32 / 8.0 - 0.5)
}

fn check(m: usize, n: usize, k: usize) {
    assert!(
        gemm_common::sme_thresholds::C32.wants_sme(m, n, k),
        "{m}x{n}x{k} does not reach the SME kernel"
    );

    let mut lhs = GuardedBuf::new(m * k);
    for (i, x) in lhs.as_mut_slice().iter_mut().enumerate() {
        *x = val(i);
    }
    let rhs: Vec<Complex32> = (0..k * n).map(|i| val(i + 5)).collect();
    let mut dst = vec![Complex32::new(0.0, 0.0); m * n];

    unsafe {
        gemm_c32::gemm::f32::get_gemm_fn()(
            m,
            n,
            k,
            dst.as_mut_ptr(),
            m as isize,
            1,
            false,
            lhs.data,
            m as isize,
            1,
            rhs.as_ptr(),
            k as isize,
            1,
            Complex32::new(0.0, 0.0),
            Complex32::new(1.0, 0.0),
            false,
            false,
            false,
            Parallelism::None,
        );
    }

    let lhs = lhs.as_mut_slice();
    for j in 0..n {
        for i in 0..m {
            let mut s = Complex32::new(0.0, 0.0);
            for kk in 0..k {
                s += lhs[i + kk * m] * rhs[kk + j * k];
            }
            let got = dst[i + j * m];
            assert!(
                (got - s).l1_norm() <= 1e-4 * s.l1_norm().max(1.0),
                "m={m} n={n} k={k} at ({i}, {j}): got {got}, want {s}"
            );
        }
    }
}

#[test]
fn sme_does_not_read_past_the_lhs_tail() {
    // `m % 16 == 8` with a column-major lhs: the trailing row panel is 8 rows and
    // is not packed.
    for &(m, n, k) in &[(24, 128, 256), (40, 64, 256), (72, 64, 128)] {
        check(m, n, k);
    }
}
