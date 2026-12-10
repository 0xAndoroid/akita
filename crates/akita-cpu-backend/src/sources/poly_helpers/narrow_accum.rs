//! Proven-safe i16 partial accumulators for sparse negacyclic products.

use akita_challenges::SparseChallenge;

#[cfg(target_arch = "aarch64")]
pub(crate) struct PreparedNarrowTerms<const D: usize> {
    pos_one: Vec<u16>,
    neg_one: Vec<u16>,
    scaled: Vec<(u16, i16)>,
}

#[cfg(target_arch = "aarch64")]
impl<const D: usize> PreparedNarrowTerms<D> {
    pub(super) fn new(challenge: &SparseChallenge) -> Option<Self> {
        if D > usize::from(u16::MAX) || challenge.positions.len() != challenge.coeffs.len() {
            return None;
        }
        let mut pos_one = Vec::new();
        let mut neg_one = Vec::new();
        let mut scaled = Vec::new();
        for (&position, &coefficient) in challenge.positions.iter().zip(&challenge.coeffs) {
            let position = position as usize;
            if position >= D {
                return None;
            }
            let offset = (D - position) as u16;
            match coefficient {
                0 => {}
                1 => pos_one.push(offset),
                -1 => neg_one.push(offset),
                c => scaled.push((offset, i16::from(c))),
            }
        }
        Some(Self {
            pos_one,
            neg_one,
            scaled,
        })
    }
}

#[cfg(target_arch = "aarch64")]
pub(super) mod neon {
    use super::PreparedNarrowTerms;
    use std::arch::aarch64::{
        int16x8_t, int32x4_t, vaddq_s16, vaddw_high_s16, vaddw_s16, vceqq_s16, vdup_n_s16,
        vdupq_n_s16, vdupq_n_u16, vget_low_s16, vget_low_s8, vld1q_s16, vld1q_s32, vld1q_s8,
        vmaxvq_u16, vmlal_high_s16, vmlal_s16, vmlaq_s16, vmovl_high_s8, vmovl_s8, vnegq_s16,
        vorrq_u16, vst1q_s16, vst1q_s32, vsubq_s16, vsubw_high_s16, vsubw_s16,
    };
    use std::mem::{offset_of, size_of, MaybeUninit};

    #[repr(C, align(16))]
    struct NegacyclicPlaneI16<const D: usize> {
        neg: [i16; D],
        pos: [i16; D],
    }

    #[inline(always)]
    fn assert_negacyclic_layout<const D: usize>() {
        const {
            assert!(size_of::<NegacyclicPlaneI16<D>>() == 4 * D);
            assert!(offset_of!(NegacyclicPlaneI16<D>, pos) == 2 * D);
        }
    }

    /// # Safety
    /// Requires NEON and `D` divisible by 16.
    #[target_feature(enable = "neon")]
    unsafe fn fill_from_i8<const D: usize>(
        plane: &[i8; D],
        ext: &mut MaybeUninit<NegacyclicPlaneI16<D>>,
    ) {
        debug_assert!(D.is_multiple_of(16));
        assert_negacyclic_layout::<D>();
        let src = plane.as_ptr();
        let base = ext.as_mut_ptr().cast::<i16>();
        let neg_ptr = base;
        // SAFETY: `assert_negacyclic_layout` guarantees `pos` sits immediately at `base + D`.
        let pos_ptr = unsafe { base.add(D) };
        let mut i = 0usize;
        while i < D {
            // SAFETY: `i + 16 <= D` holds because `D` is a multiple of 16.
            unsafe {
                let raw = vld1q_s8(src.add(i));
                let lo = vmovl_s8(vget_low_s8(raw));
                let hi = vmovl_high_s8(raw);
                vst1q_s16(pos_ptr.add(i), lo);
                vst1q_s16(pos_ptr.add(i + 8), hi);
                vst1q_s16(neg_ptr.add(i), vnegq_s16(lo));
                vst1q_s16(neg_ptr.add(i + 8), vnegq_s16(hi));
            }
            i += 16;
        }
    }

    /// # Safety
    /// Requires NEON and `D` divisible by 16.
    #[target_feature(enable = "neon")]
    unsafe fn fill_from_i16<const D: usize>(
        plane: &[i16; D],
        ext: &mut MaybeUninit<NegacyclicPlaneI16<D>>,
    ) -> bool {
        debug_assert!(D.is_multiple_of(16));
        assert_negacyclic_layout::<D>();
        let src = plane.as_ptr();
        let base = ext.as_mut_ptr().cast::<i16>();
        let neg_ptr = base;
        // SAFETY: `assert_negacyclic_layout` guarantees `pos` sits immediately at `base + D`.
        let pos_ptr = unsafe { base.add(D) };
        let min_vec = vdupq_n_s16(i16::MIN);
        let mut has_min = vdupq_n_u16(0);
        let mut i = 0usize;
        while i < D {
            // SAFETY: `i + 16 <= D` holds because `D` is a multiple of 16.
            unsafe {
                let v0 = vld1q_s16(src.add(i));
                let v1 = vld1q_s16(src.add(i + 8));
                has_min = vorrq_u16(has_min, vceqq_s16(v0, min_vec));
                has_min = vorrq_u16(has_min, vceqq_s16(v1, min_vec));
                vst1q_s16(pos_ptr.add(i), v0);
                vst1q_s16(pos_ptr.add(i + 8), v1);
                vst1q_s16(neg_ptr.add(i), vnegq_s16(v0));
                vst1q_s16(neg_ptr.add(i + 8), vnegq_s16(v1));
            }
            i += 16;
        }
        vmaxvq_u16(has_min) == 0
    }

    /// # Safety
    /// Requires NEON, `D >= VECS * 8` divisible by `VECS * 8`, and `ext_ptr` readable for `2 * D` `i16`s.
    #[target_feature(enable = "neon")]
    unsafe fn acc_ext_to_i16_tiles_width<const D: usize, const VECS: usize>(
        ext_ptr: *const i16,
        terms: &PreparedNarrowTerms<D>,
        acc: &mut [i16; D],
    ) {
        let tile_len = VECS * 8;
        debug_assert!(D >= tile_len && D.is_multiple_of(tile_len));
        let dst_ptr = acc.as_mut_ptr();
        let mut tile = 0usize;
        while tile < D {
            // SAFETY: `tile + tile_len <= D`, and every `off` in `terms` satisfies
            // `1 <= off <= D`, so `off + tile + tile_len <= 2 * D`.
            unsafe {
                let dp = dst_ptr.add(tile);
                let mut a: [int16x8_t; VECS] = std::array::from_fn(|k| vld1q_s16(dp.add(k * 8)));
                for &off in &terms.pos_one {
                    let sp = ext_ptr.add(usize::from(off) + tile);
                    for (k, acc_v) in a.iter_mut().enumerate() {
                        *acc_v = vaddq_s16(*acc_v, vld1q_s16(sp.add(k * 8)));
                    }
                }
                for &off in &terms.neg_one {
                    let sp = ext_ptr.add(usize::from(off) + tile);
                    for (k, acc_v) in a.iter_mut().enumerate() {
                        *acc_v = vsubq_s16(*acc_v, vld1q_s16(sp.add(k * 8)));
                    }
                }
                for &(off, scale) in &terms.scaled {
                    let sp = ext_ptr.add(usize::from(off) + tile);
                    let sv = vdupq_n_s16(scale);
                    for (k, acc_v) in a.iter_mut().enumerate() {
                        *acc_v = vmlaq_s16(*acc_v, vld1q_s16(sp.add(k * 8)), sv);
                    }
                }
                for (k, &acc_v) in a.iter().enumerate() {
                    vst1q_s16(dp.add(k * 8), acc_v);
                }
            }
            tile += tile_len;
        }
    }

    /// # Safety
    /// Requires NEON, `D >= 64` divisible by 64, and `ext_ptr` readable for `2 * D` `i16`s.
    #[target_feature(enable = "neon")]
    unsafe fn acc_ext_to_i16_tiles<const D: usize>(
        ext_ptr: *const i16,
        terms: &PreparedNarrowTerms<D>,
        acc: &mut [i16; D],
    ) {
        if D.is_multiple_of(128) {
            // SAFETY: caller guarantees `ext_ptr` has `2 * D` initialized `i16` elements.
            unsafe { acc_ext_to_i16_tiles_width::<D, 16>(ext_ptr, terms, acc) };
        } else {
            // SAFETY: caller guarantees `D >= 64 && D % 64 == 0` and `ext_ptr` has `2 * D` elements.
            unsafe { acc_ext_to_i16_tiles_width::<D, 8>(ext_ptr, terms, acc) };
        }
    }

    /// # Safety
    /// Requires NEON, `D >= 64` divisible by 64, and `ext_ptr` readable for `2 * D` `i16`s.
    #[target_feature(enable = "neon")]
    unsafe fn acc_ext_to_i32_tiles<const D: usize>(
        ext_ptr: *const i16,
        terms: &PreparedNarrowTerms<D>,
        wide: &mut [i32; D],
    ) {
        debug_assert!(D >= 64 && D.is_multiple_of(64));
        let dst_ptr = wide.as_mut_ptr();
        let mut tile = 0usize;
        while tile < D {
            // SAFETY: `tile + 64 <= D`, and every `off` in `terms` satisfies
            // `1 <= off <= D`, so `off + tile + 64 <= 2 * D`.
            unsafe {
                let dp = dst_ptr.add(tile);
                let mut a: [int32x4_t; 16] = std::array::from_fn(|k| vld1q_s32(dp.add(k * 4)));
                for &off in &terms.pos_one {
                    let sp = ext_ptr.add(usize::from(off) + tile);
                    for k in 0..8 {
                        let v = vld1q_s16(sp.add(k * 8));
                        a[2 * k] = vaddw_s16(a[2 * k], vget_low_s16(v));
                        a[2 * k + 1] = vaddw_high_s16(a[2 * k + 1], v);
                    }
                }
                for &off in &terms.neg_one {
                    let sp = ext_ptr.add(usize::from(off) + tile);
                    for k in 0..8 {
                        let v = vld1q_s16(sp.add(k * 8));
                        a[2 * k] = vsubw_s16(a[2 * k], vget_low_s16(v));
                        a[2 * k + 1] = vsubw_high_s16(a[2 * k + 1], v);
                    }
                }
                for &(off, scale) in &terms.scaled {
                    let sp = ext_ptr.add(usize::from(off) + tile);
                    let s_lo = vdup_n_s16(scale);
                    let s_q = vdupq_n_s16(scale);
                    for k in 0..8 {
                        let v = vld1q_s16(sp.add(k * 8));
                        a[2 * k] = vmlal_s16(a[2 * k], vget_low_s16(v), s_lo);
                        a[2 * k + 1] = vmlal_high_s16(a[2 * k + 1], v, s_q);
                    }
                }
                for (k, &acc_v) in a.iter().enumerate() {
                    vst1q_s32(dp.add(k * 4), acc_v);
                }
            }
            tile += 64;
        }
    }

    /// # Safety
    ///
    /// The caller must ensure NEON is available and `D` is a positive multiple of 64.
    #[inline]
    pub(in super::super) unsafe fn sparse_mul_acc_i8_prepared<const D: usize>(
        digit_plane: &[i8; D],
        terms: &PreparedNarrowTerms<D>,
        acc: &mut [i16; D],
    ) {
        let mut ext = MaybeUninit::<NegacyclicPlaneI16<D>>::uninit();
        // SAFETY: the caller guarantees the tile size and NEON. `fill_from_i8` initializes
        // all `2 * D` elements of `ext` before `acc_ext_to_i16_tiles` reads them.
        unsafe {
            fill_from_i8(digit_plane, &mut ext);
            acc_ext_to_i16_tiles::<D>(ext.as_ptr().cast(), terms, acc);
        }
    }

    /// # Safety
    ///
    /// The caller must ensure NEON is available and `D` is a positive multiple of 64.
    #[inline]
    pub(in super::super) unsafe fn sparse_mul_acc_i16_prepared<const D: usize>(
        digit_plane: &[i16; D],
        terms: &PreparedNarrowTerms<D>,
        acc: &mut [i16; D],
    ) -> bool {
        let mut ext = MaybeUninit::<NegacyclicPlaneI16<D>>::uninit();
        // SAFETY: the caller guarantees the tile size and NEON. On success, `fill_from_i16` initializes
        // all `2 * D` elements of `ext` before `acc_ext_to_i16_tiles` reads them.
        unsafe {
            if !fill_from_i16(digit_plane, &mut ext) {
                return false;
            }
            acc_ext_to_i16_tiles::<D>(ext.as_ptr().cast(), terms, acc);
        }
        true
    }

    /// # Safety
    ///
    /// The caller must ensure NEON is available and `D` is a positive multiple of 64.
    #[inline]
    pub(in super::super) unsafe fn sparse_mul_acc_i8_to_i32_prepared<const D: usize>(
        digit_plane: &[i8; D],
        terms: &PreparedNarrowTerms<D>,
        wide: &mut [i32; D],
    ) {
        let mut ext = MaybeUninit::<NegacyclicPlaneI16<D>>::uninit();
        // SAFETY: the caller guarantees the tile size and NEON. `fill_from_i8` initializes
        // all `2 * D` elements of `ext` before `acc_ext_to_i32_tiles` reads them.
        unsafe {
            fill_from_i8(digit_plane, &mut ext);
            acc_ext_to_i32_tiles::<D>(ext.as_ptr().cast(), terms, wide);
        }
    }

    /// # Safety
    ///
    /// The caller must ensure NEON is available and `D` is a positive multiple of 64.
    #[inline]
    pub(in super::super) unsafe fn sparse_mul_acc_i16_to_i32_prepared<const D: usize>(
        digit_plane: &[i16; D],
        terms: &PreparedNarrowTerms<D>,
        wide: &mut [i32; D],
    ) -> bool {
        let mut ext = MaybeUninit::<NegacyclicPlaneI16<D>>::uninit();
        // SAFETY: the caller guarantees the tile size and NEON. On success, `fill_from_i16` initializes
        // all `2 * D` elements of `ext` before `acc_ext_to_i32_tiles` reads them.
        unsafe {
            if !fill_from_i16(digit_plane, &mut ext) {
                return false;
            }
            acc_ext_to_i32_tiles::<D>(ext.as_ptr().cast(), terms, wide);
        }
        true
    }

    /// Widen `narrow` into `wide` and zero `narrow`.
    ///
    /// # Safety
    ///
    /// The caller must ensure NEON is available and `D` is a multiple of 16.
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn flush_narrow_accumulator<const D: usize>(
        narrow: &mut [[i16; D]],
        wide: &mut [[i32; D]],
    ) {
        debug_assert_eq!(narrow.len(), wide.len());
        debug_assert!(D.is_multiple_of(16));
        let zero = vdupq_n_s16(0);
        for (narrow_ring, wide_ring) in narrow.iter_mut().zip(wide) {
            let np = narrow_ring.as_mut_ptr();
            let wp = wide_ring.as_mut_ptr();
            let mut i = 0usize;
            while i < D {
                // SAFETY: `i + 16 <= D` and `&mut` slices cannot alias.
                unsafe {
                    let n0 = vld1q_s16(np.add(i));
                    let n1 = vld1q_s16(np.add(i + 8));
                    let w0 = vaddw_s16(vld1q_s32(wp.add(i)), vget_low_s16(n0));
                    let w1 = vaddw_high_s16(vld1q_s32(wp.add(i + 4)), n0);
                    let w2 = vaddw_s16(vld1q_s32(wp.add(i + 8)), vget_low_s16(n1));
                    let w3 = vaddw_high_s16(vld1q_s32(wp.add(i + 12)), n1);
                    vst1q_s32(wp.add(i), w0);
                    vst1q_s32(wp.add(i + 4), w1);
                    vst1q_s32(wp.add(i + 8), w2);
                    vst1q_s32(wp.add(i + 12), w3);
                    vst1q_s16(np.add(i), zero);
                    vst1q_s16(np.add(i + 8), zero);
                }
                i += 16;
            }
        }
    }
}

#[inline(always)]
fn accumulate_segment<T: Copy + Into<i16>>(src: &[T], dst: &mut [i16], scale: i16) {
    debug_assert_eq!(src.len(), dst.len());
    match scale {
        1 => src.iter().zip(dst).for_each(|(&v, acc)| *acc += v.into()),
        -1 => src.iter().zip(dst).for_each(|(&v, acc)| *acc -= v.into()),
        2 => src
            .iter()
            .zip(dst)
            .for_each(|(&v, acc)| *acc += v.into() << 1),
        -2 => src
            .iter()
            .zip(dst)
            .for_each(|(&v, acc)| *acc -= v.into() << 1),
        _ => src
            .iter()
            .zip(dst)
            .for_each(|(&v, acc)| *acc += v.into() * scale),
    }
}

#[inline(always)]
fn sparse_mul_acc_terms_generic<T: Copy + Into<i16>, const D: usize>(
    digit_plane: &[T; D],
    positions: &[u32],
    coefficients: &[i8],
    acc: &mut [i16; D],
) {
    debug_assert_eq!(positions.len(), coefficients.len());
    for (&position, &coefficient) in positions.iter().zip(coefficients) {
        debug_assert!(position < D as u32);
        let position = position as usize;
        let split = D - position;
        let scale = i16::from(coefficient);
        accumulate_segment(&digit_plane[..split], &mut acc[position..], scale);
        if position > 0 {
            accumulate_segment(&digit_plane[split..], &mut acc[..position], -scale);
        }
    }
}

/// Accumulate one sparse negacyclic product into a proven-safe i16 partial sum.
///
/// The caller must prove that the complete partial sum stays in the i16 range.
#[inline(always)]
pub(super) fn sparse_mul_acc<const D: usize>(
    digit_plane: &[i8; D],
    challenge: &SparseChallenge,
    acc: &mut [i16; D],
) {
    sparse_mul_acc_terms_generic(digit_plane, &challenge.positions, &challenge.coeffs, acc);
}

#[inline(always)]
pub(super) fn sparse_mul_acc_terms<const D: usize>(
    digit_plane: &[i8; D],
    positions: &[u32],
    coefficients: &[i8],
    acc: &mut [i16; D],
) {
    sparse_mul_acc_terms_generic(digit_plane, positions, coefficients, acc);
}

/// Signed-i16 source variant of [`sparse_mul_acc`].
#[inline(always)]
pub(super) fn sparse_mul_acc_i16<const D: usize>(
    digit_plane: &[i16; D],
    challenge: &SparseChallenge,
    acc: &mut [i16; D],
) {
    sparse_mul_acc_terms_generic(digit_plane, &challenge.positions, &challenge.coeffs, acc);
}

#[inline(always)]
pub(super) fn sparse_mul_acc_i16_terms<const D: usize>(
    digit_plane: &[i16; D],
    positions: &[u32],
    coefficients: &[i8],
    acc: &mut [i16; D],
) {
    sparse_mul_acc_terms_generic(digit_plane, positions, coefficients, acc);
}

#[cfg(all(test, target_arch = "aarch64"))]
mod neon_tests {
    use super::*;

    fn check_dimension<const D: usize>() {
        let mut plane_i8 = [0i8; D];
        let mut plane_i16 = [0i16; D];
        for i in 0..D {
            plane_i8[i] = match i {
                0 => i8::MIN,
                1 => i8::MAX,
                _ => ((i * 29 + 7) % 127) as i8 - 63,
            };
            plane_i16[i] = ((i * 37 + 11) % 255) as i16 - 127;
        }
        let challenge = SparseChallenge {
            positions: vec![0, 1, 7, 15, 16, 31, 33, (D / 2) as u32, (D - 1) as u32].into(),
            coeffs: vec![1, -1, 2, -2, 3, -3, 0, 1, -1].into(),
        };
        let terms = PreparedNarrowTerms::<D>::new(&challenge).expect("valid D");

        let mut expected_i8_narrow = [17i16; D];
        sparse_mul_acc(&plane_i8, &challenge, &mut expected_i8_narrow);
        let mut actual_i8_narrow = [17i16; D];
        // SAFETY: the test uses positive multiples of 64 on aarch64 with baseline NEON.
        unsafe { neon::sparse_mul_acc_i8_prepared(&plane_i8, &terms, &mut actual_i8_narrow) };
        assert_eq!(actual_i8_narrow, expected_i8_narrow, "i8 narrow D={D}");

        let mut expected_i16_narrow = [-23i16; D];
        sparse_mul_acc_i16(&plane_i16, &challenge, &mut expected_i16_narrow);
        let mut actual_i16_narrow = [-23i16; D];
        // SAFETY: the test uses positive multiples of 64 on aarch64 with baseline NEON.
        assert!(unsafe {
            neon::sparse_mul_acc_i16_prepared(&plane_i16, &terms, &mut actual_i16_narrow)
        });
        assert_eq!(actual_i16_narrow, expected_i16_narrow, "i16 narrow D={D}");

        let mut expected_i8_wide = [1000i32; D];
        for (w, &n) in expected_i8_wide.iter_mut().zip(&expected_i8_narrow) {
            *w += i32::from(n) - 17;
        }
        let mut actual_i8_wide = [1000i32; D];
        // SAFETY: the test uses positive multiples of 64 on aarch64 with baseline NEON.
        unsafe { neon::sparse_mul_acc_i8_to_i32_prepared(&plane_i8, &terms, &mut actual_i8_wide) };
        assert_eq!(actual_i8_wide, expected_i8_wide, "i8 direct wide D={D}");

        let mut expected_i16_wide = [-500i32; D];
        for (w, &n) in expected_i16_wide.iter_mut().zip(&expected_i16_narrow) {
            *w += i32::from(n) + 23;
        }
        let mut actual_i16_wide = [-500i32; D];
        // SAFETY: the test uses positive multiples of 64 on aarch64 with baseline NEON.
        assert!(unsafe {
            neon::sparse_mul_acc_i16_to_i32_prepared(&plane_i16, &terms, &mut actual_i16_wide)
        });
        assert_eq!(actual_i16_wide, expected_i16_wide, "i16 direct wide D={D}");

        let mut min_plane = plane_i16;
        min_plane[D - 3] = i16::MIN;
        let mut scratch_narrow = [0i16; D];
        let mut scratch_wide = [0i32; D];
        // SAFETY: the test uses positive multiples of 64 on aarch64 with baseline NEON.
        assert!(!unsafe {
            neon::sparse_mul_acc_i16_prepared(&min_plane, &terms, &mut scratch_narrow)
        });
        // SAFETY: the test uses positive multiples of 64 on aarch64 with baseline NEON.
        assert!(!unsafe {
            neon::sparse_mul_acc_i16_to_i32_prepared(&min_plane, &terms, &mut scratch_wide)
        });

        let mut narrow_rings = vec![actual_i8_narrow, actual_i16_narrow];
        let mut wide_rings = vec![[50i32; D], [-75i32; D]];
        let expected_flushed: Vec<[i32; D]> = narrow_rings
            .iter()
            .zip(&wide_rings)
            .map(|(n, w)| std::array::from_fn(|j| w[j] + i32::from(n[j])))
            .collect();
        // SAFETY: `D` is a multiple of 64 (hence 16) and slices have equal length.
        unsafe { neon::flush_narrow_accumulator(&mut narrow_rings, &mut wide_rings) };
        assert_eq!(wide_rings, expected_flushed, "flush D={D}");
        assert_eq!(narrow_rings, vec![[0i16; D]; 2], "flush zeroed D={D}");
    }

    #[test]
    fn neon_narrow_and_wide_match_portable_for_i8_and_i16() {
        check_dimension::<64>();
        check_dimension::<128>();
        check_dimension::<512>();
        check_dimension::<1024>();
    }
}
