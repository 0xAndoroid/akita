#[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
use std::mem::size_of;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ntt::avx::{self, AvxNttMode};
use crate::ntt::butterfly::forward_ntt;
#[cfg(all(feature = "ntt-inline", target_arch = "riscv64"))]
use crate::ntt::jolt;
#[cfg(target_arch = "aarch64")]
use crate::ntt::neon;
use crate::ntt::prime::{MontCoeff, NttPrime, PrimeWidth, I32_LAZY_DOT_BATCH};
use crate::{CanonicalEncoding, CyclotomicRing, Field};
use akita_error::AkitaError;

use super::convert::CenteredI16NttConverter;
use super::{CrtNttParamSet, CyclotomicCrtNtt, DigitMontLut};

impl<W: PrimeWidth, const K: usize, const D: usize> CyclotomicCrtNtt<W, K, D> {
    /// The additive identity (all zeros in every CRT limb).
    pub fn zero() -> Self {
        Self {
            limbs: [[MontCoeff::from_raw(W::default()); D]; K],
        }
    }

    /// Multiply a row-major prepared matrix by one signed-i16 ring vector.
    ///
    /// The caller must select this CRT profile from an exact bound covering
    /// `num_cols` and the accepted signed-input class. Shape relationships are
    /// checked before indexing so verifier callers reject malformed prepared
    /// state rather than panicking.
    pub fn mat_vec_i16<F: Field + CanonicalEncoding>(
        matrix: &[Self],
        num_rows: usize,
        num_cols: usize,
        rhs: &[[i16; D]],
        params: &CrtNttParamSet<W, K, D>,
    ) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError> {
        let accumulators = Self::mat_vec_i16_ntt(matrix, num_rows, num_cols, rhs, params)?;
        Ok(accumulators
            .iter()
            .map(|accumulator| accumulator.to_ring(params))
            .collect())
    }

    /// Multiply a prepared matrix by signed-i16 rings, retaining NTT-domain
    /// accumulators so the arithmetic core is independent of the output field.
    pub(crate) fn mat_vec_i16_ntt(
        matrix: &[Self],
        num_rows: usize,
        num_cols: usize,
        rhs: &[[i16; D]],
        params: &CrtNttParamSet<W, K, D>,
    ) -> Result<Vec<Self>, AkitaError> {
        if rhs.len() != num_cols {
            return Err(AkitaError::InvalidSize {
                expected: num_cols,
                actual: rhs.len(),
            });
        }
        let required = num_rows.checked_mul(num_cols).ok_or_else(|| {
            AkitaError::InvalidInput("prepared NTT matrix extent overflow".into())
        })?;
        let matrix = matrix.get(..required).ok_or_else(|| {
            AkitaError::InvalidSetup("prepared NTT matrix prefix is undersized".into())
        })?;
        if num_rows == 0 || num_cols == 0 {
            return Ok(vec![Self::zero(); num_rows]);
        }

        let converter = CenteredI16NttConverter::new(params, rhs);
        let mut accumulators = vec![Self::zero(); num_rows];
        if !params.uses_lazy_i32_dot() {
            let mut transformed = Self::zero();
            for (column, digits) in rhs.iter().enumerate() {
                if digits.iter().all(|&digit| digit == 0) {
                    continue;
                }
                converter.transform_into(digits, &mut transformed);
                for (accumulator, row) in accumulators.iter_mut().zip(matrix.chunks_exact(num_cols))
                {
                    let matrix_entry = row.get(column).ok_or_else(|| {
                        AkitaError::InvalidSetup("prepared NTT matrix row is undersized".into())
                    })?;
                    accumulator.add_assign_pointwise_mul(matrix_entry, &transformed, params);
                }
            }
            return Ok(accumulators);
        }

        const BATCH: usize = I32_LAZY_DOT_BATCH;
        let mut transformed = vec![Self::zero(); BATCH.min(num_cols)];
        for batch_start in (0..num_cols).step_by(BATCH) {
            let batch_end = (batch_start + BATCH).min(num_cols);
            let width = batch_end - batch_start;
            let mut dense = 0;
            for (digits, slot) in rhs[batch_start..batch_end].iter().zip(&mut transformed) {
                if digits.iter().all(|&digit| digit == 0) {
                    break;
                }
                converter.transform_into(digits, slot);
                dense += 1;
            }

            if dense == width {
                for (accumulator, row) in accumulators.iter_mut().zip(matrix.chunks_exact(num_cols))
                {
                    accumulator.add_assign_pointwise_dot(
                        &row[batch_start..batch_end],
                        &transformed[..width],
                        params,
                    );
                }
                continue;
            }
            // Preserve the zero-ring fast path when a batch is not fully dense.
            let scratch = &mut transformed[0];
            for (offset, digits) in rhs[batch_start..batch_end].iter().enumerate() {
                if digits.iter().all(|&digit| digit == 0) {
                    continue;
                }
                converter.transform_into(digits, scratch);
                let column = batch_start + offset;
                for (accumulator, row) in accumulators.iter_mut().zip(matrix.chunks_exact(num_cols))
                {
                    let matrix_entry = row.get(column).ok_or_else(|| {
                        AkitaError::InvalidSetup("prepared NTT matrix row is undersized".into())
                    })?;
                    accumulator.add_assign_pointwise_mul(matrix_entry, scratch, params);
                }
            }
        }
        Ok(accumulators)
    }

    /// Hint the CPU to load every cache line of `self` into L1.
    ///
    /// Batched kernels that read prepared matrix entries only after a burst
    /// of transform work call this before that work, so the loads overlap it.
    /// The hint has no architectural effect. It is emitted only on x86: Apple
    /// cores already prefetch these streams, and explicit `prfm` hints
    /// measured slower there.
    #[inline(always)]
    pub fn prefetch(&self) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            #[cfg(target_arch = "x86")]
            use std::arch::x86::{_mm_prefetch, _MM_HINT_T0};
            #[cfg(target_arch = "x86_64")]
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            const LINE: usize = 64;

            let base = self.limbs.as_ptr().cast::<i8>();
            for offset in (0..size_of::<Self>()).step_by(LINE) {
                // SAFETY: `offset` stays inside `self`, and a prefetch hint
                // never faults or writes memory.
                unsafe { _mm_prefetch::<_MM_HINT_T0>(base.add(offset)) };
            }
        }
    }

    /// Accumulate a short pointwise dot product in CRT+NTT domain.
    ///
    /// The prepared backend chooses whether to fuse the products or apply the
    /// canonical single-product primitive repeatedly.
    ///
    /// # Panics
    ///
    /// Panics if the slices differ in length or exceed the backend-independent
    /// six-product arithmetic ceiling.
    #[inline(always)]
    pub fn add_assign_pointwise_dot(
        &mut self,
        lhs: &[Self],
        rhs: &[Self],
        params: &CrtNttParamSet<W, K, D>,
    ) {
        assert_eq!(lhs.len(), rhs.len(), "pointwise dot length mismatch");
        assert!(
            lhs.len() <= I32_LAZY_DOT_BATCH,
            "pointwise dot exceeds lazy reduction bound"
        );

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if params.uses_lazy_i32_dot() {
            for k in 0..K {
                let lhs_pointers: [*const i32; I32_LAZY_DOT_BATCH] = std::array::from_fn(|index| {
                    lhs.get(index).map_or(std::ptr::null(), |entry| {
                        entry.limbs[k].as_ptr().cast::<i32>()
                    })
                });
                let rhs_pointers: [*const i32; I32_LAZY_DOT_BATCH] = std::array::from_fn(|index| {
                    rhs.get(index).map_or(std::ptr::null(), |entry| {
                        entry.limbs[k].as_ptr().cast::<i32>()
                    })
                });
                let prime = params.primes[k];
                // SAFETY: the stored plan proves AVX2 support. Pointer arrays
                // contain `lhs.len()` valid D-element limbs, and the dispatch
                // predicate also proves `W == i32`.
                unsafe {
                    avx::pointwise_dot_acc_i32(
                        self.limbs[k].as_mut_ptr().cast::<i32>(),
                        lhs_pointers.as_ptr(),
                        rhs_pointers.as_ptr(),
                        lhs.len(),
                        D,
                        prime.p.to_i64() as i32,
                        prime.pinv.to_i64() as i32,
                    )
                }
            }
            return;
        }

        #[cfg(target_arch = "aarch64")]
        if params.uses_lazy_i32_dot() {
            for k in 0..K {
                let lhs_pointers: [*const i32; I32_LAZY_DOT_BATCH] = std::array::from_fn(|index| {
                    lhs.get(index).map_or(std::ptr::null(), |entry| {
                        entry.limbs[k].as_ptr().cast::<i32>()
                    })
                });
                let rhs_pointers: [*const i32; I32_LAZY_DOT_BATCH] = std::array::from_fn(|index| {
                    rhs.get(index).map_or(std::ptr::null(), |entry| {
                        entry.limbs[k].as_ptr().cast::<i32>()
                    })
                });
                let prime = params.primes[k];
                // SAFETY: the stored plan proves NEON support. Pointer arrays
                // contain `lhs.len()` valid D-element limbs, and the dispatch
                // predicate also proves `W == i32`.
                unsafe {
                    neon::pointwise_dot_acc_i32(
                        self.limbs[k].as_mut_ptr().cast::<i32>(),
                        lhs_pointers.as_ptr(),
                        rhs_pointers.as_ptr(),
                        lhs.len(),
                        D,
                        prime.p.to_i64() as i32,
                        prime.pinv.to_i64() as i32,
                    )
                }
            }
            return;
        }

        #[cfg(all(feature = "ntt-inline", target_arch = "riscv64"))]
        if params.uses_lazy_i32_dot() {
            for k in 0..K {
                jolt::pointwise_dot_acc(
                    &mut self.limbs[k],
                    |product| &lhs[product].limbs[k],
                    |product| &rhs[product].limbs[k],
                    lhs.len(),
                    params.primes[k],
                );
            }
            return;
        }

        for (lhs, rhs) in lhs.iter().zip(rhs) {
            self.add_assign_pointwise_mul(lhs, rhs, params);
        }
    }

    #[inline(always)]
    fn add_assign_pointwise_mul_limb(
        acc_limb: &mut [MontCoeff<W>; D],
        lhs_limb: &[MontCoeff<W>; D],
        rhs_limb: &[MontCoeff<W>; D],
        prime: NttPrime<W>,
    ) {
        let mut idx = 0usize;
        while idx + 4 <= D {
            for lane in 0..4 {
                let i = idx + lane;
                let prod = prime.mul(lhs_limb[i], rhs_limb[i]);
                let sum = MontCoeff::from_raw(acc_limb[i].raw().wrapping_add(prod.raw()));
                acc_limb[i] = prime.reduce_range(sum);
            }
            idx += 4;
        }

        while idx < D {
            let prod = prime.mul(lhs_limb[idx], rhs_limb[idx]);
            let sum = MontCoeff::from_raw(acc_limb[idx].raw().wrapping_add(prod.raw()));
            acc_limb[idx] = prime.reduce_range(sum);
            idx += 1;
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[inline(always)]
    unsafe fn add_assign_pointwise_mul_limb_x86(
        acc_limb: &mut [MontCoeff<W>; D],
        lhs_limb: &[MontCoeff<W>; D],
        rhs_limb: &[MontCoeff<W>; D],
        prime: NttPrime<W>,
        mode: AvxNttMode,
    ) {
        // SAFETY: caller checked x86 SIMD dispatch. `MontCoeff<W>` is
        // transparent over the sealed `i16`/`i32` widths and the arrays are
        // valid for `D`.
        unsafe {
            if size_of::<W>() == size_of::<i16>() {
                avx::pointwise_mul_acc_i16(
                    acc_limb.as_mut_ptr() as *mut i16,
                    lhs_limb.as_ptr() as *const i16,
                    rhs_limb.as_ptr() as *const i16,
                    D,
                    prime.p.to_i64() as i16,
                    prime.pinv.to_i64() as i16,
                );
            } else if size_of::<W>() == size_of::<i32>() {
                match mode {
                    AvxNttMode::Avx2 => avx::pointwise_mul_acc_i32(
                        acc_limb.as_mut_ptr() as *mut i32,
                        lhs_limb.as_ptr() as *const i32,
                        rhs_limb.as_ptr() as *const i32,
                        D,
                        prime.p.to_i64() as i32,
                        prime.pinv.to_i64() as i32,
                    ),
                    AvxNttMode::Avx512 => avx::pointwise_mul_acc_i32_avx512(
                        acc_limb.as_mut_ptr() as *mut i32,
                        lhs_limb.as_ptr() as *const i32,
                        rhs_limb.as_ptr() as *const i32,
                        D,
                        prime.p.to_i64() as i32,
                        prime.pinv.to_i64() as i32,
                    ),
                }
            }
        }
    }

    /// Transform a short run of signed-i8 columns and accumulate their
    /// pointwise dot product into every output row.
    ///
    /// The backend processes one CRT limb at a time, so six-product lazy
    /// reduction needs `6 * D` scratch coefficients instead of `6 * K * D`.
    /// The caller must select a backend whose [`CrtNttParamSet::pointwise_dot_batch_size`]
    /// is greater than one and pass no more than that many columns.
    ///
    /// # Panics
    ///
    /// Panics if the parameter set does not select the lazy i32 dot kernel, or
    /// if `digits` is empty or exceeds the selected batch size.
    #[inline]
    pub fn add_assign_col_pointwise_dot_i8_multi_with_lut_scratch(
        accs: &mut [Self],
        ntt_mat: &[&[Self]],
        column_start: usize,
        digits: &[[i8; D]],
        params: &CrtNttParamSet<W, K, D>,
        lut: &DigitMontLut<W, K>,
        scratch: &mut [[MontCoeff<W>; D]; I32_LAZY_DOT_BATCH],
    ) {
        assert_eq!(accs.len(), ntt_mat.len());
        assert!(
            params.uses_lazy_i32_dot(),
            "lazy pointwise dot requires an i32 batched parameter set"
        );
        assert!(
            !digits.is_empty() && digits.len() <= params.pointwise_dot_batch_size(),
            "lazy pointwise dot batch must fit the selected kernel"
        );

        for k in 0..K {
            for (dst, digit) in scratch.iter_mut().zip(digits) {
                lut.fill_ntt_limb::<false, D>(k, digit, params, dst);
            }
            #[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
            let rhs_pointers: [*const i32; I32_LAZY_DOT_BATCH] = std::array::from_fn(|index| {
                digits
                    .get(index)
                    .map_or(std::ptr::null(), |_| scratch[index].as_ptr().cast::<i32>())
            });
            let prime = params.primes[k];

            for (acc, matrix_row) in accs.iter_mut().zip(ntt_mat) {
                #[cfg(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64"))]
                let lhs_pointers: [*const i32; I32_LAZY_DOT_BATCH] = std::array::from_fn(|index| {
                    digits.get(index).map_or(std::ptr::null(), |_| {
                        matrix_row[column_start + index].limbs[k]
                            .as_ptr()
                            .cast::<i32>()
                    })
                });

                #[cfg(target_arch = "aarch64")]
                unsafe {
                    neon::pointwise_dot_acc_i32(
                        acc.limbs[k].as_mut_ptr().cast::<i32>(),
                        lhs_pointers.as_ptr(),
                        rhs_pointers.as_ptr(),
                        digits.len(),
                        D,
                        prime.p.to_i64() as i32,
                        prime.pinv.to_i64() as i32,
                    );
                }

                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                unsafe {
                    avx::pointwise_dot_acc_i32(
                        acc.limbs[k].as_mut_ptr().cast::<i32>(),
                        lhs_pointers.as_ptr(),
                        rhs_pointers.as_ptr(),
                        digits.len(),
                        D,
                        prime.p.to_i64() as i32,
                        prime.pinv.to_i64() as i32,
                    );
                }
                #[cfg(all(feature = "ntt-inline", target_arch = "riscv64"))]
                jolt::pointwise_dot_acc(
                    &mut acc.limbs[k],
                    |product| &matrix_row[column_start + product].limbs[k],
                    |product| &scratch[product],
                    digits.len(),
                    prime,
                );
            }
        }
    }

    /// Accumulate `mat_row * rhs(digits)` into each `accs[row]` for an arbitrary
    /// number of rows, sharing one digit CRT+NTT conversion across every row.
    ///
    /// `accs[row]` and `ntt_mat[row][col]` are the accumulator and matrix cell
    /// for output row `row`. This generalizes the former single/pair/triple
    /// `_with_lut_scratch` kernels: the rhs conversion (LUT + forward NTT) is
    /// the only shared cost, computed once per CRT limb and reused across all
    /// rows. The per-row multiply-accumulate is identical to the single-row
    /// kernel, so wider `n_a` amortizes the conversion without changing math.
    #[inline]
    pub fn add_assign_col_pointwise_mul_i8_multi_with_lut_scratch(
        accs: &mut [Self],
        ntt_mat: &[&[Self]],
        col: usize,
        digits: &[i8; D],
        params: &CrtNttParamSet<W, K, D>,
        lut: &DigitMontLut<W, K>,
        scratch: &mut [[MontCoeff<W>; D]; K],
    ) {
        debug_assert_eq!(accs.len(), ntt_mat.len());

        #[cfg(target_arch = "aarch64")]
        if params.kernel_plan.uses_neon() {
            for (k, scratch_limb) in scratch.iter_mut().enumerate() {
                lut.fill_ntt_limb::<false, D>(k, digits, params, scratch_limb);
            }

            for (k, rhs_limb) in scratch.iter().enumerate() {
                let prime = params.primes[k];
                for (acc, mat_row) in accs.iter_mut().zip(ntt_mat.iter()) {
                    let lhs = &mat_row[col];
                    unsafe {
                        if size_of::<W>() == size_of::<i32>() {
                            neon::pointwise_mul_acc_i32(
                                acc.limbs[k].as_mut_ptr() as *mut i32,
                                lhs.limbs[k].as_ptr() as *const i32,
                                rhs_limb.as_ptr() as *const i32,
                                D,
                                prime.p.to_i64() as i32,
                                prime.pinv.to_i64() as i32,
                            );
                        } else {
                            neon::pointwise_mul_acc_i16(
                                acc.limbs[k].as_mut_ptr() as *mut i16,
                                lhs.limbs[k].as_ptr() as *const i16,
                                rhs_limb.as_ptr() as *const i16,
                                D,
                                prime.p.to_i64() as i16,
                                prime.pinv.to_i64() as i16,
                            );
                        }
                    }
                }
            }
            return;
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let x86_mode = params.kernel_plan.x86_pointwise_mode();
        for (k, (scratch_limb, tw)) in scratch.iter_mut().zip(params.twiddles.iter()).enumerate() {
            for (dst, &digit) in scratch_limb.iter_mut().zip(digits.iter()) {
                *dst = lut.get(k, digit);
            }
            forward_ntt(scratch_limb, params.primes[k], tw, params.kernel_plan);

            let prime = params.primes[k];
            for (acc, mat_row) in accs.iter_mut().zip(ntt_mat.iter()) {
                let lhs = &mat_row[col];
                let acc_limb = &mut acc.limbs[k];
                let lhs_limb = &lhs.limbs[k];
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if let Some(mode) = x86_mode {
                    // SAFETY: guarded by x86 runtime dispatch.
                    unsafe {
                        Self::add_assign_pointwise_mul_limb_x86(
                            acc_limb,
                            lhs_limb,
                            scratch_limb,
                            prime,
                            mode,
                        );
                    }
                    continue;
                }
                Self::add_assign_pointwise_mul_limb(acc_limb, lhs_limb, scratch_limb, prime);
            }
        }
    }

    /// Add another CRT+NTT element in place and reduce each coefficient.
    pub fn add_assign_reduced(&mut self, rhs: &Self, params: &CrtNttParamSet<W, K, D>) {
        #[cfg(all(target_arch = "aarch64", feature = "parallel"))]
        if params.kernel_plan.uses_neon() {
            for k in 0..K {
                let prime = params.primes[k];
                unsafe {
                    if size_of::<W>() == size_of::<i32>() {
                        neon::add_reduce_i32(
                            self.limbs[k].as_mut_ptr() as *mut i32,
                            rhs.limbs[k].as_ptr() as *const i32,
                            D,
                            prime.p.to_i64() as i32,
                        );
                    } else {
                        neon::add_reduce_i16(
                            self.limbs[k].as_mut_ptr() as *mut i16,
                            rhs.limbs[k].as_ptr() as *const i16,
                            D,
                            prime.p.to_i64() as i16,
                        );
                    }
                }
            }
            return;
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Some(mode) = params.kernel_plan.x86_pointwise_mode() {
            if size_of::<W>() == size_of::<i16>() {
                for k in 0..K {
                    let prime = params.primes[k];
                    unsafe {
                        avx::add_reduce_i16(
                            self.limbs[k].as_mut_ptr() as *mut i16,
                            rhs.limbs[k].as_ptr() as *const i16,
                            D,
                            prime.p.to_i64() as i16,
                        );
                    }
                }
                return;
            }
            if size_of::<W>() == size_of::<i32>() {
                for k in 0..K {
                    let prime = params.primes[k];
                    unsafe {
                        match mode {
                            AvxNttMode::Avx2 => avx::add_reduce_i32(
                                self.limbs[k].as_mut_ptr() as *mut i32,
                                self.limbs[k].as_ptr() as *const i32,
                                rhs.limbs[k].as_ptr() as *const i32,
                                D,
                                prime.p.to_i64() as i32,
                            ),
                            AvxNttMode::Avx512 => avx::add_reduce_i32_avx512(
                                self.limbs[k].as_mut_ptr() as *mut i32,
                                self.limbs[k].as_ptr() as *const i32,
                                rhs.limbs[k].as_ptr() as *const i32,
                                D,
                                prime.p.to_i64() as i32,
                            ),
                        }
                    }
                }
                return;
            }
        }

        for (k, (limb, rhs_limb)) in self.limbs.iter_mut().zip(rhs.limbs.iter()).enumerate() {
            let prime = params.primes[k];
            for (a, b) in limb.iter_mut().zip(rhs_limb.iter()) {
                let sum = MontCoeff::from_raw(a.raw().wrapping_add(b.raw()));
                *a = prime.reduce_range(sum);
            }
        }
    }

    /// Accumulate `lhs * rhs` into `self` in CRT+NTT domain.
    ///
    /// On AArch64, this uses the fused NEON pointwise-multiply-accumulate kernel
    /// when available; otherwise it falls back to the scalar loop.
    #[inline(always)]
    pub fn add_assign_pointwise_mul(
        &mut self,
        lhs: &Self,
        rhs: &Self,
        params: &CrtNttParamSet<W, K, D>,
    ) {
        #[cfg(target_arch = "aarch64")]
        if params.kernel_plan.uses_neon() {
            for k in 0..K {
                let prime = params.primes[k];
                unsafe {
                    if size_of::<W>() == size_of::<i32>() {
                        neon::pointwise_mul_acc_i32(
                            self.limbs[k].as_mut_ptr() as *mut i32,
                            lhs.limbs[k].as_ptr() as *const i32,
                            rhs.limbs[k].as_ptr() as *const i32,
                            D,
                            prime.p.to_i64() as i32,
                            prime.pinv.to_i64() as i32,
                        );
                    } else {
                        neon::pointwise_mul_acc_i16(
                            self.limbs[k].as_mut_ptr() as *mut i16,
                            lhs.limbs[k].as_ptr() as *const i16,
                            rhs.limbs[k].as_ptr() as *const i16,
                            D,
                            prime.p.to_i64() as i16,
                            prime.pinv.to_i64() as i16,
                        );
                    }
                }
            }
            return;
        }

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let x86_mode = params.kernel_plan.x86_pointwise_mode();
        for k in 0..K {
            let prime = params.primes[k];
            let acc_limb = &mut self.limbs[k];
            let lhs_limb = &lhs.limbs[k];
            let rhs_limb = &rhs.limbs[k];
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if let Some(mode) = x86_mode {
                // SAFETY: guarded by x86 runtime dispatch.
                unsafe {
                    Self::add_assign_pointwise_mul_limb_x86(
                        acc_limb, lhs_limb, rhs_limb, prime, mode,
                    );
                }
                continue;
            }
            Self::add_assign_pointwise_mul_limb(acc_limb, lhs_limb, rhs_limb, prime);
        }
    }
}

impl<const K: usize, const D: usize> CyclotomicCrtNtt<i32, K, D> {
    /// Transform one centered-`i16` ring into a single negacyclic i32 CRT limb.
    #[inline]
    pub fn forward_ntt_centered_i16_limb(
        dst: &mut [MontCoeff<i32>; D],
        coefficients: &[i16; D],
        limb: usize,
        params: &CrtNttParamSet<i32, K, D>,
    ) {
        let prime = params.primes[limb];
        let twiddles = &params.twiddles[limb];
        #[cfg(target_arch = "aarch64")]
        if params.kernel_plan.uses_neon() {
            // SAFETY: `dst` and `coefficients` are disjoint arrays of length `D`.
            unsafe {
                neon::forward_ntt_centered_i16_i32(dst, coefficients, prime, twiddles);
            }
            return;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if crate::ntt::butterfly::use_x86_transform_ntt::<D>(params.kernel_plan) {
            // SAFETY: `use_x86_transform_ntt` verified AVX2 and `D >= 64`.
            unsafe {
                avx::forward_ntt_centered_i16_i32(
                    dst,
                    coefficients,
                    prime,
                    twiddles,
                    params.kernel_plan.uses_avx512_transform(),
                );
            }
            return;
        }
        for (slot, &digit) in dst.iter_mut().zip(coefficients.iter()) {
            *slot = prime.from_canonical(i32::from(digit));
        }
        forward_ntt(dst, prime, twiddles, params.kernel_plan);
    }

    /// # Safety
    /// `D >= 32`, `D % 4 == 0`, and `dst_packed` must be valid for
    /// `((D / 4) - 1) * dst_vec_stride + 4` writable `MontCoeff<i32>` elements.
    #[inline]
    pub unsafe fn forward_ntt_centered_i16_limb_centered_packed(
        dst_packed: *mut MontCoeff<i32>,
        dst_vec_stride: usize,
        coefficients: &[i16; D],
        limb: usize,
        params: &CrtNttParamSet<i32, K, D>,
    ) {
        debug_assert!(D >= 32 && D.is_multiple_of(4));
        let prime = params.primes[limb];
        #[cfg(target_arch = "aarch64")]
        if params.uses_lazy_i32_dot() {
            let twiddles = &params.twiddles[limb];
            // SAFETY: caller guarantees `dst_packed` is valid for packed scatter
            // and `uses_lazy_i32_dot()` proves NEON support.
            neon::forward_ntt_centered_i16_i32_centered_packed(
                dst_packed,
                dst_vec_stride,
                coefficients,
                prime,
                twiddles,
            );
            return;
        }
        let mut tmp = [MontCoeff::from_raw(0i32); D];
        Self::forward_ntt_centered_i16_limb(&mut tmp, coefficients, limb, params);
        for j_vec in 0..(D / 4) {
            let src = j_vec * 4;
            let dst = dst_packed.add(j_vec * dst_vec_stride);
            for lane in 0..4 {
                *dst.add(lane) = MontCoeff::from_raw(prime.center(tmp[src + lane].raw()));
            }
        }
    }

    /// # Safety
    /// `count <= cols_per_group`, `count <= 20`, `D % 4 == 0`, `acc_ptrs.len() == rhs_bases.len()`.
    /// `lhs_base` and `rhs_bases[b]` must hold centered `MontCoeff<i32>` (`|raw| <= p/2`) for their
    /// packed tiles; `acc_ptrs[b]` must be mutually disjoint and writable for `limb_count * D`.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "prover-only FFI-style kernel passes unpacked pointers and packed-tile geometry"
    )]
    pub unsafe fn pointwise_dot_acc_limb_packed_blocks(
        acc_ptrs: &[*mut MontCoeff<i32>],
        lhs_base: *const MontCoeff<i32>,
        rhs_bases: &[*const MontCoeff<i32>],
        count: usize,
        cols_per_group: usize,
        limb_count: usize,
        prime_idx: usize,
        params: &CrtNttParamSet<i32, K, D>,
    ) {
        debug_assert!(count <= 20);
        debug_assert!(count <= cols_per_group);
        debug_assert!(D.is_multiple_of(4));
        debug_assert_eq!(acc_ptrs.len(), rhs_bases.len());
        if count == 0 || acc_ptrs.is_empty() || limb_count == 0 {
            return;
        }
        let prime = params.primes[prime_idx];
        #[cfg(target_arch = "aarch64")]
        if params.uses_lazy_i32_dot() {
            // SAFETY: `MontCoeff<i32>` is `#[repr(transparent)]` over `i32`,
            // so slice pointers have identical layout and alignment.
            let acc_i32 =
                std::slice::from_raw_parts(acc_ptrs.as_ptr().cast::<*mut i32>(), acc_ptrs.len());
            let rhs_i32 = std::slice::from_raw_parts(
                rhs_bases.as_ptr().cast::<*const i32>(),
                rhs_bases.len(),
            );
            neon::pointwise_dot_acc_i32_packed_limbs(
                acc_i32,
                lhs_base.cast::<i32>(),
                rhs_i32,
                count,
                cols_per_group,
                limb_count,
                D,
                prime.p,
                prime.pinv,
            );
            return;
        }

        let p = prime.p;
        let pinv = prime.pinv;
        let num_j_vecs = D / 4;
        let lhs_j_stride = cols_per_group * limb_count * 4;
        let rhs_j_stride = cols_per_group * 4;
        for (&acc_ptr, &rhs_ptr) in acc_ptrs.iter().zip(rhs_bases.iter()) {
            for limb in 0..limb_count {
                for j_vec in 0..num_j_vecs {
                    for lane in 0..4 {
                        let mut raw_sum = 0_i64;
                        for m in 0..count {
                            let l_off = j_vec * lhs_j_stride + (m * limb_count + limb) * 4 + lane;
                            let r_off = j_vec * rhs_j_stride + m * 4 + lane;
                            // SAFETY: caller guarantees valid packed inputs.
                            let (l, r) = unsafe {
                                ((*lhs_base.add(l_off)).raw(), (*rhs_ptr.add(r_off)).raw())
                            };
                            raw_sum += i64::from(l) * i64::from(r);
                        }
                        let correction = (raw_sum as i32).wrapping_mul(pinv);
                        let reduced =
                            ((raw_sum - i64::from(correction) * i64::from(p)) >> 32) as i32;
                        let reduced = prime.reduce_range(MontCoeff::from_raw(reduced));
                        let a_off = limb * D + j_vec * 4 + lane;
                        // SAFETY: caller guarantees `acc_ptr` is uniquely writable for `limb_count * D`.
                        let acc_slot = unsafe { &mut *acc_ptr.add(a_off) };
                        let sum = MontCoeff::from_raw(acc_slot.raw().wrapping_add(reduced.raw()));
                        *acc_slot = prime.reduce_range(sum);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod centered_strided_tests {
    use super::*;
    use crate::ntt::tables::{Q32_NUM_PRIMES, Q32_PRIMES};
    use crate::ntt::NttKernelPlan;

    fn assert_packed_dot_matches_reference<const D: usize>(
        params: &CrtNttParamSet<i32, Q32_NUM_PRIMES, D>,
    ) {
        let num_j_vecs = D / 4;
        for prime_idx in 0..Q32_NUM_PRIMES {
            let prime = params.primes[prime_idx];
            let (half, p) = (prime.p / 2, i128::from(prime.p));
            let inv_r = i128::from(prime.to_canonical(MontCoeff::from_raw(1)));
            for limb_count in [2usize, 3, 5] {
                for count in [1usize, 5, 10, 15, 18, 20] {
                    let cols_per_group = count.max(5);
                    let (lhs_stride, rhs_stride) =
                        (cols_per_group * limb_count * 4, cols_per_group * 4);
                    for blocks in [1usize, 2, 3, 5, 8] {
                        let lhs: Vec<_> = (0..num_j_vecs * lhs_stride)
                            .map(|idx| {
                                let (j_vec, rem) = (idx / lhs_stride, idx % lhs_stride);
                                let (ml, lane) = (rem / 4, rem % 4);
                                let (m, limb, i) =
                                    (ml / limb_count, ml % limb_count, j_vec * 4 + lane);
                                MontCoeff::from_raw(match (limb + m + i) % 4 {
                                    0 => half,
                                    1 => -half,
                                    2 => half - m as i32 - limb as i32,
                                    _ => -(half - i as i32),
                                })
                            })
                            .collect();
                        let rhs: Vec<_> = (0..blocks * num_j_vecs * rhs_stride)
                            .map(|idx| {
                                let (b, rem) = (
                                    idx / (num_j_vecs * rhs_stride),
                                    idx % (num_j_vecs * rhs_stride),
                                );
                                let (j_vec, r2) = (rem / rhs_stride, rem % rhs_stride);
                                let (m, i) = (r2 / 4, j_vec * 4 + r2 % 4);
                                MontCoeff::from_raw(if (b + m + i) % 2 == 0 { half } else { -half })
                            })
                            .collect();
                        let mut acc: Vec<_> = (0..blocks * limb_count * D)
                            .map(|idx| {
                                let (b, rem) = (idx / (limb_count * D), idx % (limb_count * D));
                                let (limb, i) = (rem / D, rem % D);
                                MontCoeff::from_raw(if (b + limb + i) % 2 == 0 {
                                    prime.p - 1
                                } else {
                                    ((i + limb * 17) as i32 * 137) % prime.p
                                })
                            })
                            .collect();
                        let expected = acc.clone();
                        let acc_ptrs: Vec<_> = (0..blocks)
                            .map(|b| acc[b * limb_count * D..].as_mut_ptr())
                            .collect();
                        let rhs_ptrs: Vec<_> = (0..blocks)
                            .map(|b| rhs[b * num_j_vecs * rhs_stride..].as_ptr())
                            .collect();
                        // SAFETY: disjoint slices sized for the packed layout.
                        unsafe {
                            CyclotomicCrtNtt::pointwise_dot_acc_limb_packed_blocks(
                                &acc_ptrs,
                                lhs.as_ptr(),
                                &rhs_ptrs,
                                count,
                                cols_per_group,
                                limb_count,
                                prime_idx,
                                params,
                            );
                        }
                        for b in 0..blocks {
                            for limb in 0..limb_count {
                                for i in 0..D {
                                    let (j_vec, lane) = (i / 4, i % 4);
                                    let sum: i128 = (0..count)
                                        .map(|m| {
                                            let l = lhs[j_vec * lhs_stride
                                                + (m * limb_count + limb) * 4
                                                + lane]
                                                .raw();
                                            let r = rhs[b * num_j_vecs * rhs_stride
                                                + j_vec * rhs_stride
                                                + m * 4
                                                + lane]
                                                .raw();
                                            i128::from(l) * i128::from(r)
                                        })
                                        .sum();
                                    let a_idx = (b * limb_count + limb) * D + i;
                                    let exp_tot = (i128::from(expected[a_idx].raw())
                                        + (sum.rem_euclid(p) * inv_r).rem_euclid(p))
                                    .rem_euclid(p);
                                    assert_eq!(i128::from(acc[a_idx].raw()).rem_euclid(p), exp_tot);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn assert_packed_centered_ntt_matches_contiguous<const D: usize>(
        params: &CrtNttParamSet<i32, Q32_NUM_PRIMES, D>,
    ) {
        let (cols_per_group, num_j_vecs, vec_stride) = (20usize, D / 4, 80usize);
        let patterns: [[i16; D]; 5] = [
            [0; D],
            [i16::MAX; D],
            [i16::MIN; D],
            std::array::from_fn(|i| if i % 2 == 0 { 8192 } else { -8192 }),
            std::array::from_fn(|i| ((i as i32 * 257 - 113) % 16385 - 8192) as i16),
        ];
        let mut scalar_params = params.clone();
        scalar_params.kernel_plan = NttKernelPlan::SCALAR;
        let sentinel = MontCoeff::from_raw(0x55aa_55aa_u32 as i32);
        for limb in 0..Q32_NUM_PRIMES {
            let prime = params.primes[limb];
            for (pat_idx, coeffs) in patterns.iter().enumerate() {
                let mut reference = [MontCoeff::from_raw(0i32); D];
                CyclotomicCrtNtt::forward_ntt_centered_i16_limb(
                    &mut reference,
                    coeffs,
                    limb,
                    &scalar_params,
                );
                for slot in &mut reference {
                    *slot = MontCoeff::from_raw(prime.center(slot.raw()));
                }
                let col = (pat_idx * 3 + limb) % cols_per_group;
                let mut packed = vec![sentinel; num_j_vecs * vec_stride];
                // SAFETY: `packed` has `num_j_vecs * vec_stride` elements and `col < cols_per_group`.
                unsafe {
                    CyclotomicCrtNtt::forward_ntt_centered_i16_limb_centered_packed(
                        packed.as_mut_ptr().add(col * 4),
                        vec_stride,
                        coeffs,
                        limb,
                        params,
                    );
                }
                for j_vec in 0..num_j_vecs {
                    for m in 0..cols_per_group {
                        for lane in 0..4 {
                            let expected = if m == col {
                                reference[j_vec * 4 + lane].raw()
                            } else {
                                sentinel.raw()
                            };
                            assert_eq!(
                                packed[(j_vec * cols_per_group + m) * 4 + lane].raw(),
                                expected
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn packed_centered_ntt_and_dot_match_reference() {
        for plan in [None, Some(NttKernelPlan::SCALAR)] {
            macro_rules! check_ntt {
                ($d:expr) => {{
                    let mut p = CrtNttParamSet::<i32, Q32_NUM_PRIMES, $d>::new(Q32_PRIMES);
                    if let Some(k) = plan {
                        p.kernel_plan = k;
                    }
                    assert_packed_centered_ntt_matches_contiguous(&p);
                    p
                }};
            }
            let p32 = check_ntt!(32);
            let _ = (check_ntt!(64), check_ntt!(128), check_ntt!(1024));
            assert_packed_dot_matches_reference(&p32);
        }
    }
}
