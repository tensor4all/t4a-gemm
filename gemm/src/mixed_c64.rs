//! Mixed complex/real GEMM with a tile-local, unscaled accumulator.
#![allow(clippy::too_many_arguments)]

use crate::{c64, gemm::UnsupportedMixedGemm, Parallelism};
use core::any::TypeId;
use gemm_common::{
    dyn_stack::{MemStack, StackReq},
    pack_operands::PackOperand,
    simd::Scalar,
    Ptr,
};

mod sealed {
    pub trait Sealed {}
    impl Sealed for (super::c64, f64) {}
}

/// The supported mixed operand pair: `c64 × f64 → c64`.
pub trait MixedComplexGemmToC64: sealed::Sealed {}
impl MixedComplexGemmToC64 for (c64, f64) {}

const MR: usize = 2;
const NR: usize = 4;
const KC: usize = 512;

fn scratch(k: usize) -> StackReq {
    StackReq::new::<c64>((MR + NR) * k.min(KC))
}

/// Packed panel scratch for [`gemm_mixed_c64_with_stack`]. Rayon uses worker-local buffers.
pub fn gemm_mixed_c64_scratch<Lhs, Rhs>(
    m: usize,
    n: usize,
    k: usize,
    parallelism: Parallelism,
) -> StackReq
where
    (Lhs, Rhs): MixedComplexGemmToC64,
{
    #[cfg(feature = "rayon")]
    if let Parallelism::Rayon(_) = parallelism {
        return StackReq::EMPTY;
    }
    let _ = parallelism;
    if m == 0 || n == 0 || k == 0 {
        StackReq::EMPTY
    } else {
        scratch(k)
    }
}

/// Computes `dst = old_scale * dst + product_scale * (lhs * rhs)` using complex arithmetic.
/// The real RHS is promoted while packing. If `read_dst` is false or `old_scale` is zero,
/// the destination is not read. An empty product has no effect; zero depth omits the product term.
///
/// ```compile_fail
/// use gemm::{c64, gemm_mixed_c64_scratch, Parallelism};
/// gemm_mixed_c64_scratch::<f64, c64>(1, 1, 1, Parallelism::None);
/// ```
///
/// # Safety
/// Strided source and destination views must be valid for their stated dimensions and
/// signed strides. Destination elements must be disjoint and must not alias either source.
/// If the destination is read, its elements must be initialized.
pub unsafe fn gemm_mixed_c64<Lhs: 'static, Rhs: 'static>(
    m: usize,
    n: usize,
    k: usize,
    dst: *mut c64,
    dst_cs: isize,
    dst_rs: isize,
    read_dst: bool,
    lhs: *const Lhs,
    lhs_cs: isize,
    lhs_rs: isize,
    rhs: *const Rhs,
    rhs_cs: isize,
    rhs_rs: isize,
    old_scale: f64,
    product_scale: f64,
    parallelism: Parallelism,
) where
    (Lhs, Rhs): MixedComplexGemmToC64,
{
    let _ = dispatch(
        m,
        n,
        k,
        dst,
        dst_cs,
        dst_rs,
        read_dst,
        lhs,
        lhs_cs,
        lhs_rs,
        rhs,
        rhs_cs,
        rhs_rs,
        old_scale,
        product_scale,
        parallelism,
        None,
    );
}

/// Like [`gemm_mixed_c64`], with caller-owned sequential packing storage.
///
/// # Panics
/// Panics before writing any output if the sequential stack is too short.
/// Use [`gemm_mixed_c64_scratch`] to size it. Rayon ignores the provided stack.
///
/// # Safety
/// The views must satisfy the same requirements as [`gemm_mixed_c64`].
pub unsafe fn gemm_mixed_c64_with_stack<Lhs: 'static, Rhs: 'static>(
    m: usize,
    n: usize,
    k: usize,
    dst: *mut c64,
    dst_cs: isize,
    dst_rs: isize,
    read_dst: bool,
    lhs: *const Lhs,
    lhs_cs: isize,
    lhs_rs: isize,
    rhs: *const Rhs,
    rhs_cs: isize,
    rhs_rs: isize,
    old_scale: f64,
    product_scale: f64,
    parallelism: Parallelism,
    stack: &mut MemStack,
) where
    (Lhs, Rhs): MixedComplexGemmToC64,
{
    let _ = dispatch(
        m,
        n,
        k,
        dst,
        dst_cs,
        dst_rs,
        read_dst,
        lhs,
        lhs_cs,
        lhs_rs,
        rhs,
        rhs_cs,
        rhs_rs,
        old_scale,
        product_scale,
        parallelism,
        Some(stack),
    );
}

unsafe fn dispatch<Lhs: 'static, Rhs: 'static>(
    m: usize,
    n: usize,
    k: usize,
    dst: *mut c64,
    dst_cs: isize,
    dst_rs: isize,
    read_dst: bool,
    lhs: *const Lhs,
    lhs_cs: isize,
    lhs_rs: isize,
    rhs: *const Rhs,
    rhs_cs: isize,
    rhs_rs: isize,
    old_scale: f64,
    product_scale: f64,
    parallelism: Parallelism,
    stack: Option<&mut MemStack>,
) -> Result<(), UnsupportedMixedGemm> {
    if TypeId::of::<Lhs>() != TypeId::of::<c64>() || TypeId::of::<Rhs>() != TypeId::of::<f64>() {
        return Err(UnsupportedMixedGemm);
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    let old_scale = if read_dst { old_scale } else { 0.0 };
    let dst = Ptr(dst);
    let lhs = Ptr(lhs.cast::<c64>().cast_mut());
    let rhs = Ptr(rhs.cast::<f64>().cast_mut());
    let columns = n.div_ceil(NR);
    let run = |lo, hi, stack| unsafe {
        blocked(
            m,
            n,
            k,
            dst,
            dst_cs,
            dst_rs,
            lhs,
            lhs_cs,
            lhs_rs,
            rhs,
            rhs_cs,
            rhs_rs,
            old_scale,
            product_scale,
            lo,
            hi,
            stack,
        );
    };
    #[cfg(feature = "rayon")]
    if let Parallelism::Rayon(threads) = parallelism {
        let jobs = if threads == 0 {
            columns
        } else {
            threads.min(columns)
        };
        let width = columns.div_ceil(jobs);
        gemm_common::gemm::par_for_each(columns.div_ceil(width), |job| {
            run(
                job * width,
                ((job * width).saturating_add(width)).min(columns),
                None,
            );
        });
        return Ok(());
    }
    let _ = parallelism;
    run(0, columns, stack);
    Ok(())
}

unsafe fn blocked<Lhs: PackOperand<c64>, Rhs: PackOperand<c64>>(
    m: usize,
    n: usize,
    k: usize,
    dst: Ptr<c64>,
    dst_cs: isize,
    dst_rs: isize,
    lhs: Ptr<Lhs>,
    lhs_cs: isize,
    lhs_rs: isize,
    rhs: Ptr<Rhs>,
    rhs_cs: isize,
    rhs_rs: isize,
    old_scale: f64,
    product_scale: f64,
    lo: usize,
    hi: usize,
    stack: Option<&mut MemStack>,
) {
    let zero = c64::new(0.0, 0.0);
    if k == 0 && old_scale == 1.0 {
        return;
    }
    if k != 0 {
        // Scratch is reserved before any output write.
        let req = scratch(k);
        // Keep backing storage alive for the duration of the blocked loop below.
        return with_panels(req, k, stack, |panel| unsafe {
            tiles(
                m,
                n,
                k,
                dst,
                dst_cs,
                dst_rs,
                lhs,
                lhs_cs,
                lhs_rs,
                rhs,
                rhs_cs,
                rhs_rs,
                old_scale,
                product_scale,
                lo,
                hi,
                panel,
            );
        });
    }
    for j in lo * NR..hi.saturating_mul(NR).min(n) {
        for i in 0..m {
            let out = dst.0.wrapping_offset(
                (j as isize)
                    .wrapping_mul(dst_cs)
                    .wrapping_add((i as isize).wrapping_mul(dst_rs)),
            );
            out.write(if old_scale == 0.0 {
                zero
            } else {
                out.read() * old_scale
            });
        }
    }
}

fn with_panels(req: StackReq, k: usize, stack: Option<&mut MemStack>, f: impl FnOnce(*mut c64)) {
    let mut owned;
    let stack = match stack {
        Some(stack) => stack,
        None => {
            #[cfg(feature = "std")]
            {
                owned = gemm_common::gemm::PackBuffer::take(req);
            }
            #[cfg(not(feature = "std"))]
            {
                owned = gemm_common::dyn_stack::MemBuffer::new(req);
            }
            MemStack::new(&mut owned)
        }
    };
    let (panel, _) =
        stack.make_aligned_uninit::<c64>((MR + NR) * k.min(KC), core::mem::align_of::<c64>());
    f(panel.as_mut_ptr().cast());
}

unsafe fn tiles<Lhs: PackOperand<c64>, Rhs: PackOperand<c64>>(
    m: usize,
    n: usize,
    k: usize,
    dst: Ptr<c64>,
    dst_cs: isize,
    dst_rs: isize,
    lhs: Ptr<Lhs>,
    lhs_cs: isize,
    lhs_rs: isize,
    rhs: Ptr<Rhs>,
    rhs_cs: isize,
    rhs_rs: isize,
    old_scale: f64,
    product_scale: f64,
    lo: usize,
    hi: usize,
    panel: *mut c64,
) {
    let zero = c64::new(0.0, 0.0);
    let packed_rhs = panel.add(MR * k.min(KC));
    for col in lo..hi {
        let j = col * NR;
        let nc = (n - j).min(NR);
        for i in (0..m).step_by(MR) {
            let mc = (m - i).min(MR);
            let mut acc = [zero; MR * NR];
            let mut block = [zero; MR * NR];
            for p in (0..k).step_by(KC) {
                let depth = (k - p).min(KC);
                let a = lhs.0.wrapping_offset(
                    (p as isize)
                        .wrapping_mul(lhs_cs)
                        .wrapping_add((i as isize).wrapping_mul(lhs_rs)),
                );
                let b = rhs.0.wrapping_offset(
                    (j as isize)
                        .wrapping_mul(rhs_cs)
                        .wrapping_add((p as isize).wrapping_mul(rhs_rs)),
                );
                Lhs::pack_lhs::<Scalar, 1, MR>(
                    Scalar,
                    mc,
                    depth,
                    Ptr(panel),
                    Ptr(a),
                    lhs_cs,
                    lhs_rs,
                    MR * depth,
                );
                // The full-height kernel loads both lanes even for a one-row tail.
                if mc != MR {
                    for d in 0..depth {
                        panel.add(d * MR + 1).write(zero);
                    }
                }
                Rhs::pack_rhs::<Scalar, 1, NR>(
                    Scalar,
                    nc,
                    depth,
                    Ptr(packed_rhs),
                    Ptr(b),
                    rhs_cs,
                    rhs_rs,
                    NR * depth,
                );
                gemm_c64::microkernel::scalar::f64::x2x4(
                    mc,
                    nc,
                    depth,
                    block.as_mut_ptr(),
                    panel,
                    packed_rhs,
                    MR as isize,
                    1,
                    MR as isize,
                    NR as isize,
                    1,
                    zero,
                    c64::new(1.0, 0.0),
                    gemm_common::microkernel::COMPLEX_UNSCALED_OVERWRITE,
                    false,
                    false,
                    false,
                    panel,
                );
                for col in 0..nc {
                    for row in 0..mc {
                        let idx = col * MR + row;
                        acc[idx] += block[idx];
                    }
                }
            }
            for col in 0..nc {
                for row in 0..mc {
                    let out = dst.0.wrapping_offset(
                        ((j + col) as isize)
                            .wrapping_mul(dst_cs)
                            .wrapping_add(((i + row) as isize).wrapping_mul(dst_rs)),
                    );
                    let product = acc[col * MR + row] * product_scale;
                    out.write(if old_scale == 0.0 {
                        product
                    } else if old_scale == 1.0 {
                        out.read() + product
                    } else {
                        out.read() * old_scale + product
                    });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_mirror_before_touching_destination() {
        let sentinel = c64::new(f64::from_bits(0x7ff8_0000_0000_0042), -0.0);
        let mut dst = sentinel;
        let result = unsafe {
            dispatch::<f64, c64>(
                2,
                2,
                0,
                &mut dst,
                isize::MIN,
                isize::MIN,
                false,
                core::ptr::null(),
                isize::MIN,
                isize::MIN,
                core::ptr::null(),
                isize::MIN,
                isize::MIN,
                0.0,
                1.0,
                Parallelism::None,
                None,
            )
        };
        assert!(result.is_err());
        assert_eq!(dst.re.to_bits(), sentinel.re.to_bits());
        assert_eq!(dst.im.to_bits(), sentinel.im.to_bits());
    }
}
