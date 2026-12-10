//! Device co-processor seams for digit mat-vec and cyclic relation-quotient kernels.

use super::*;
use crate::sources::block_digits::PackedDigits;
use akita_algebra::ntt::tables::Q128_NUM_PRIMES;
use akita_params::CommitmentSliceGeometry;
use akita_types::{select_crt_ntt_params, AkitaExpandedSetup, ProtocolCrtNttParams};
use jolt_field::Prime128Offset6A23801F;
use std::any::{Any, TypeId};
use std::fmt::Debug;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

pub struct DigitMatVecFieldMatrix<'a> {
    pub ring_d: usize,
    pub primes: &'a [u32],
    pub field_modulus: u128,
    pub coeffs_words: &'a [u32],
}

pub struct PackedZeroCopyInput<'a> {
    pub num_rows: usize,
    pub num_cols: usize,
    pub storage: &'a [u8],
    pub backing_bytes: usize,
    pub device_cache: Option<&'a OnceLock<Box<dyn Any + Send + Sync>>>,
    pub bit_width: u8,
    pub tasks: &'a [(Range<usize>, usize)],
}

pub trait DigitMatVecDevice: Debug + Send + Sync {
    fn mat_vec(
        &self,
        num_rows: usize,
        num_cols: usize,
        tasks: &[Range<usize>],
        fill: &mut dyn FnMut(&mut [i8]),
    ) -> Result<Vec<u32>, AkitaError>;

    fn mat_vec_packed(
        &self,
        _num_rows: usize,
        _num_cols: usize,
        _tasks: &[Range<usize>],
        _bit_width: u8,
        _fill: &mut dyn FnMut(&mut [u8]),
    ) -> Option<Result<Vec<u32>, AkitaError>> {
        None
    }

    /// # Safety
    /// - `input.storage.as_ptr()` must be 16 KiB-aligned and backed by at least
    ///   `input.backing_bytes` initialized immutable bytes (a multiple of 16 KiB).
    /// - Any `input.device_cache` must drop strictly before those pages are mutated/freed.
    unsafe fn mat_vec_packed_zero_copy(
        &self,
        _input: &PackedZeroCopyInput<'_>,
    ) -> Option<Result<Vec<u32>, AkitaError>> {
        None
    }
}

pub type DigitMatVecFieldDeviceFactory =
    fn(DigitMatVecFieldMatrix<'_>) -> Option<Arc<dyn DigitMatVecDevice>>;

pub static DIGIT_MAT_VEC_FIELD_DEVICE: OnceLock<DigitMatVecFieldDeviceFactory> = OnceLock::new();

pub struct CyclicMatrixView<'a> {
    pub ring_d: usize,
    pub num_primes: usize,
    pub num_rows: usize,
    pub width: usize,
    pub primes: &'a [i32],
    pub fwd_twiddles: &'a [&'a [i32]],
    pub matrix_limbs: &'a [i32],
    pub matrix_backing_bytes: usize,
    pub matrix_device_cache: Option<&'a OnceLock<Box<dyn Any + Send + Sync>>>,
}

pub struct MultiSliceCyclicInput<'a> {
    pub t_hat_flat: &'a [i8],
    pub t_hat_backing_bytes: Option<usize>,
    pub planes_per_claim: usize,
    pub per_block: usize,
    pub max_blocks: usize,
    pub slice_block_ranges: &'a [(usize, usize)],
    pub digit_bound: u64,
}

pub struct SingleI8NttInput<'a> {
    pub ring_d: usize,
    pub num_primes: usize,
    pub num_rows: usize,
    pub width: usize,
    pub primes: &'a [i32],
    pub fwd_twiddles: &'a [&'a [i32]],
    pub matrix_limbs: &'a [i32],
    pub matrix_backing_bytes: Option<usize>,
    pub matrix_device_cache: Option<&'a OnceLock<Box<dyn Any + Send + Sync>>>,
    pub digits_flat: &'a [i8],
    pub digit_bound: u64,
}

pub trait CyclicQuotientDevice: Debug + Send + Sync {
    /// # Safety
    /// `matrix.matrix_limbs` must start on a 16 KiB boundary and have at least
    /// `matrix.matrix_backing_bytes` initialized, readable bytes. Keep that range
    /// allocated, readable, and immutable through the call and until any value
    /// installed in `matrix_device_cache` is destroyed, even if taken out of the
    /// cell. The cache must belong exclusively to that allocation.
    ///
    /// If `z_backing_bytes` is `Some(bytes)`, `z_flat` must start on a 16 KiB
    /// boundary and have at least `bytes` initialized, immutable bytes for this call.
    unsafe fn centered_i32_cyclic(
        &self,
        matrix: &CyclicMatrixView<'_>,
        z_flat: &[i32],
        z_backing_bytes: Option<usize>,
        max_allowed_abs: u64,
    ) -> Option<Result<Vec<i32>, AkitaError>>;

    /// # Safety
    /// The matrix backing and cache must satisfy the contract of
    /// [`Self::centered_i32_cyclic`]. If `input.t_hat_backing_bytes` is `Some(bytes)`,
    /// `input.t_hat_flat` must start on a 16 KiB boundary and have at least
    /// `bytes` initialized, immutable bytes for this call.
    unsafe fn multi_slice_i8_cyclic(
        &self,
        matrix: &CyclicMatrixView<'_>,
        input: &MultiSliceCyclicInput<'_>,
    ) -> Option<Result<Vec<i32>, AkitaError>>;

    /// # Safety
    /// If `input.matrix_backing_bytes` is `Some(bytes)`, `input.matrix_limbs`
    /// must satisfy the matrix backing and cache lifetime contract of
    /// [`Self::centered_i32_cyclic`] for that byte count.
    unsafe fn single_i8_ntt(
        &self,
        _input: &SingleI8NttInput<'_>,
    ) -> Option<Result<Vec<i32>, AkitaError>> {
        None
    }
}

pub static CYCLIC_QUOTIENT_DEVICE: OnceLock<Arc<dyn CyclicQuotientDevice>> = OnceLock::new();

#[derive(Clone, Copy)]
pub(crate) struct SharedSplit {
    pub(crate) min_columns: usize,
}

impl SharedSplit {
    pub(crate) const RECURSIVE_WITNESS: Self = Self {
        min_columns: 1 << 17,
    };
}

fn akita_field_is_le_u32x4() -> bool {
    static VERIFIED: OnceLock<bool> = OnceLock::new();
    *VERIFIED.get_or_init(|| {
        use jolt_field::{One as _, Prime128Offset6A23801F as F128, Ring as _};
        if !cfg!(target_endian = "little")
            || std::mem::size_of::<F128>() != 16
            || std::mem::align_of::<F128>() < std::mem::align_of::<u32>()
        {
            return false;
        }
        let sample = F128::from_u64(0x0102_0304_0506_0708);
        // SAFETY: size (16) and alignment (>= 4) verified above; `[u32; 4]` has no invalid patterns.
        let words: [u32; 4] = unsafe { std::mem::transmute_copy(&sample) };
        let neg_one = -F128::one();
        // SAFETY: as above; `neg_one` is a live `F128`.
        let neg_words: [u32; 4] = unsafe { std::mem::transmute_copy(&neg_one) };
        let expected_neg = neg_one.to_u128_checked().unwrap_or(0);
        let expected_neg_words = [
            expected_neg as u32,
            (expected_neg >> 32) as u32,
            (expected_neg >> 64) as u32,
            (expected_neg >> 96) as u32,
        ];
        words == [0x0506_0708, 0x0102_0304, 0, 0] && neg_words == expected_neg_words
    })
}

pub(crate) fn digit_mat_vec_prefix_field_device<F: Field + CanonicalEncoding, const D: usize>(
    expanded: &AkitaExpandedSetup<F>,
    num_elements: usize,
    factory: DigitMatVecFieldDeviceFactory,
) -> Result<Option<Arc<dyn DigitMatVecDevice>>, AkitaError> {
    if !const { crt_profile_selectable::<F>(CrtNttProfile::Q128) }
        || TypeId::of::<F>() != TypeId::of::<Prime128Offset6A23801F>()
        || !akita_field_is_le_u32x4()
    {
        return Ok(None);
    }
    let Some(num_coeffs) = num_elements.checked_mul(D) else {
        return Ok(None);
    };
    let Some(coeffs) = expanded.shared_matrix().as_field_slice().get(..num_coeffs) else {
        return Ok(None);
    };
    let Some(field_modulus) = (-F::one()).to_u128_checked().and_then(|m| m.checked_add(1)) else {
        return Ok(None);
    };
    let ProtocolCrtNttParams::Q128(params) = select_crt_ntt_params::<F, D>()? else {
        return Ok(None);
    };
    let primes = params.primes.map(|prime| prime.p as u32);
    let _span = tracing::info_span!("digit_mat_vec_device_prepare", num_elements).entered();
    // SAFETY: `F` is `Prime128Offset6A23801F`, verified to be canonical little-endian `[u32; 4]`.
    let words =
        unsafe { std::slice::from_raw_parts(coeffs.as_ptr().cast::<u32>(), num_coeffs * 4) };
    Ok(factory(DigitMatVecFieldMatrix {
        ring_d: D,
        primes: &primes,
        field_modulus,
        coeffs_words: words,
    }))
}

pub(crate) struct PackedDigitsMatVec<'a> {
    pub(crate) num_rows: usize,
    pub(crate) num_cols: usize,
    pub(crate) source: &'a PackedDigits<'a>,
    pub(crate) blocks: &'a [Range<usize>],
    pub(crate) shape: DigitShape,
    pub(crate) split: SharedSplit,
}

pub(crate) struct OuterSlicesMatVec<'a, F: Field, const D_A: usize> {
    pub(crate) n_a: usize,
    pub(crate) n_b: usize,
    pub(crate) inner_rows: &'a [&'a [CyclotomicRing<F, D_A>]],
    pub(crate) geometry: &'a CommitmentSliceGeometry,
    pub(crate) num_digits_outer: usize,
    pub(crate) log_basis_outer: u32,
}

fn lift_row_residues<F: Field + CanonicalEncoding, const D: usize>(
    row_residues: &[u32],
    params: &CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
) -> Result<CyclotomicRing<F, D>, AkitaError> {
    let mut limbs = [[0i32; D]; Q128_NUM_PRIMES];
    for ((limb, chunk), prime) in limbs
        .iter_mut()
        .zip(row_residues.chunks_exact(D))
        .zip(params.primes.iter())
    {
        for (coeff, &residue) in limb.iter_mut().zip(chunk) {
            if i64::from(residue) >= i64::from(prime.p) {
                return Err(AkitaError::Internal(
                    "device digit mat-vec returned a non-canonical residue".into(),
                ));
            }
            *coeff = residue as i32;
        }
    }
    Ok(params.ring_from_coefficient_residues::<F>(&limbs))
}

fn device_group_rows<F: Field + CanonicalEncoding, const D: usize>(
    device: &dyn DigitMatVecDevice,
    params: &CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
    req: &PackedDigitsMatVec<'_>,
    chunk_width: usize,
) -> Result<Vec<Vec<CyclotomicRing<F, D>>>, AkitaError> {
    let PackedDigitsMatVec {
        num_rows,
        num_cols,
        source,
        blocks,
        ..
    } = *req;
    let bit_width = source.digits.bit_width();
    let task_len = num_rows * Q128_NUM_PRIMES * D;
    let reconstruct = |residues: &[u32], block_tasks: &[Range<usize>]| {
        cfg_iter!(block_tasks)
            .map(|tasks| {
                let mut rows = vec![CyclotomicRing::<F, D>::zero(); num_rows];
                for task in
                    residues[tasks.start * task_len..tasks.end * task_len].chunks_exact(task_len)
                {
                    for (row, chunk) in rows.iter_mut().zip(task.chunks_exact(Q128_NUM_PRIMES * D))
                    {
                        *row += lift_row_residues::<F, D>(chunk, params)?;
                    }
                }
                Ok(rows)
            })
            .collect::<Result<Vec<_>, AkitaError>>()
    };

    if let Some((storage, backing_bytes, device_cache, view_start, stored_len)) =
        source.digits.raw_page_aligned_storage()
    {
        let stored_tail = stored_len.saturating_sub(view_start);
        if stored_tail.is_multiple_of(D) {
            let stored_rings = stored_tail / D;
            let mut zc_tasks = Vec::new();
            let mut block_tasks = Vec::with_capacity(blocks.len());
            for block in blocks {
                let first = zc_tasks.len();
                let live_width = block
                    .len()
                    .min(num_cols)
                    .min(stored_rings.saturating_sub(block.start));
                for start in (0..live_width).step_by(chunk_width) {
                    let end = (start + chunk_width).min(live_width);
                    zc_tasks.push((start..end, view_start + (block.start + start) * D));
                }
                block_tasks.push(first..zc_tasks.len());
            }
            let input = PackedZeroCopyInput {
                num_rows,
                num_cols,
                storage,
                backing_bytes,
                device_cache,
                bit_width,
                tasks: &zc_tasks,
            };
            // SAFETY: `raw_page_aligned_storage()` comes from the immutable `PageAlignedBuffer<u8>`
            // inside `source.digits` with 16 KiB alignment and drop-before-free `device_cache`.
            if let Some(result) = unsafe { device.mat_vec_packed_zero_copy(&input) } {
                let residues = result?;
                if residues.len() != zc_tasks.len() * task_len {
                    return Err(AkitaError::Internal(
                        "device digit mat-vec returned an unexpected residue count".into(),
                    ));
                }
                return reconstruct(&residues, &block_tasks);
            }
        }
    }

    let mut tasks = Vec::new();
    let mut block_tasks = Vec::with_capacity(blocks.len());
    for block in blocks {
        let first = tasks.len();
        let live_width = block.len().min(num_cols);
        for start in (0..live_width).step_by(chunk_width) {
            tasks.push(start..(start + chunk_width).min(live_width));
        }
        block_tasks.push(first..tasks.len());
    }
    let decode_error = Mutex::new(None);
    let record_err = |res: Result<(), AkitaError>| {
        if let Err(error) = res {
            *decode_error.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
        }
    };
    let mut fill =
        |rows: &mut [i8]| {
            let mut rest = rows;
            let mut parts = Vec::with_capacity(blocks.len());
            for b in blocks {
                let (head, tail) = rest.split_at_mut(b.len().min(num_cols) * D);
                rest = tail;
                parts.push((b.start, head));
            }
            record_err(cfg_into_iter!(parts).try_for_each(|(start, rows)| {
                source.digits.decode_range(start * D, rows).map(|_| ())
            }));
        };
    let mut fill_packed = |bytes: &mut [u8]| {
        let mut rest = bytes;
        let mut parts = Vec::with_capacity(blocks.len());
        for b in blocks {
            let count = b.len().min(num_cols) * D;
            let (head, tail) = rest.split_at_mut((count * usize::from(bit_width)).div_ceil(8));
            rest = tail;
            parts.push((b.start * D, count, head));
        }
        record_err(cfg_into_iter!(parts).try_for_each(|(start, count, bytes)| {
            match source.digits.copy_packed_range(start, count, bytes)? {
                true => Ok(()),
                false => Err(AkitaError::Internal(
                    "packed digit block is not whole bytes of its storage".into(),
                )),
            }
        }));
    };
    let packed = if (D * usize::from(bit_width)).is_multiple_of(8) {
        device.mat_vec_packed(num_rows, num_cols, &tasks, bit_width, &mut fill_packed)
    } else {
        None
    };
    let residues = match packed {
        Some(residues) => residues?,
        None => device.mat_vec(num_rows, num_cols, &tasks, &mut fill)?,
    };
    if let Some(error) = decode_error
        .into_inner()
        .map_err(|_| AkitaError::Internal("digit decode error slot poisoned".into()))?
    {
        return Err(error);
    }
    if residues.len() != tasks.len() * task_len {
        return Err(AkitaError::Internal(
            "device digit mat-vec returned an unexpected residue count".into(),
        ));
    }
    reconstruct(&residues, &block_tasks)
}

pub(crate) fn mat_vec_mul_packed_digits_shared<F: Field + CanonicalEncoding, const D: usize>(
    slot: &PreparedNttCache<D>,
    req: &PackedDigitsMatVec<'_>,
    device: impl FnOnce() -> Result<Option<Arc<dyn DigitMatVecDevice>>, AkitaError>,
) -> Result<Option<Vec<Vec<CyclotomicRing<F, D>>>>, AkitaError> {
    let PackedDigitsMatVec {
        num_rows,
        num_cols,
        blocks,
        shape,
        split,
        ..
    } = *req;
    let live_columns = blocks
        .iter()
        .map(|block| block.len().min(num_cols))
        .sum::<usize>();
    if !cfg!(feature = "parallel")
        || blocks.len() < 2
        || live_columns < split.min_columns
        || shape.num_digits != 1
        || !const { crt_profile_selectable::<F>(CrtNttProfile::Q128) }
    {
        return Ok(None);
    }
    validate_i8_log_basis(shape.log_basis)?;
    let Some(base) = slot.q128_base() else {
        return Ok(None);
    };
    let (Some(matrix), params) = (base.negacyclic(), base.params()) else {
        return Ok(None);
    };
    if num_rows
        .checked_mul(num_cols)
        .and_then(|elements| matrix.get(..elements))
        .is_none()
    {
        return Ok(None);
    }
    let Some(chunk_width) = safe_crt_chunk_width::<F, _, Q128_NUM_PRIMES, D>(
        params,
        num_cols,
        balanced_digit_abs_bound(shape.log_basis),
    ) else {
        return Ok(None);
    };
    let Some(device) = device()? else {
        return Ok(None);
    };
    let _span = tracing::info_span!(
        "digit_mat_vec_device",
        ring_d = D,
        num_rows,
        num_cols,
        blocks = blocks.len()
    )
    .entered();
    match device_group_rows::<F, D>(device.as_ref(), params, req, chunk_width) {
        Ok(rows) => Ok(Some(rows)),
        Err(error) => {
            tracing::warn!(%error, "device digit mat-vec failed; using the host");
            Ok(None)
        }
    }
}

pub(crate) fn mat_vec_mul_outer_slices_device<
    F: Field + CanonicalEncoding,
    const D_A: usize,
    const D_B: usize,
>(
    slot: &PreparedNttCache<D_B>,
    device: &dyn DigitMatVecDevice,
    req: &OuterSlicesMatVec<'_, F, D_A>,
) -> Result<Option<Vec<CyclotomicRing<F, D_B>>>, AkitaError> {
    let OuterSlicesMatVec {
        n_a,
        n_b,
        inner_rows,
        geometry,
        num_digits_outer,
        log_basis_outer,
    } = *req;
    if !const { crt_profile_selectable::<F>(CrtNttProfile::Q128) }
        || !D_A.is_multiple_of(D_B)
        || n_a == 0
        || n_b == 0
        || num_digits_outer == 0
        || inner_rows.len() != geometry.num_polynomials()
    {
        return Ok(None);
    }
    validate_i8_log_basis(log_basis_outer)?;
    let Some(base) = slot.q128_base() else {
        return Ok(None);
    };
    let (Some(matrix), params) = (base.negacyclic(), base.params()) else {
        return Ok(None);
    };
    let physical_width = geometry.physical_input_width();
    let num_slices = geometry.slice_count().get();
    let max_blocks = geometry.max_blocks_per_slice();
    let per_block = geometry.ring_elements_per_block_per_polynomial();
    let role_subcolumns = D_A / D_B;
    if physical_width == 0
        || num_slices == 0
        || max_blocks == 0
        || akita_error::checked::product([n_a, role_subcolumns, num_digits_outer])
            != Some(per_block)
        || akita_error::checked::product([geometry.num_polynomials(), max_blocks, per_block])
            != Some(physical_width)
        || n_b
            .checked_mul(physical_width)
            .is_none_or(|n| n > matrix.len())
        || safe_crt_chunk_width::<F, _, Q128_NUM_PRIMES, D_B>(
            params,
            physical_width,
            balanced_digit_abs_bound(log_basis_outer),
        )
        .is_none_or(|w| w < physical_width)
    {
        return Ok(None);
    }

    let block_ranges = geometry.block_ranges();
    let Some(num_live_blocks) = block_ranges.last().map(|range| range.end) else {
        return Ok(None);
    };
    let expected_inner_rings = num_live_blocks
        .checked_mul(n_a)
        .ok_or_else(|| AkitaError::Internal("inner commitment ring count overflow".into()))?;
    if inner_rows
        .iter()
        .any(|rows| rows.len() != expected_inner_rings)
    {
        return Err(AkitaError::Internal(
            "resident inner commitment row shape is invalid".into(),
        ));
    }

    let tasks = vec![0..physical_width; num_slices];
    let decompose_params = BalancedDecomposePow2Params::<F>::new(num_digits_outer, log_basis_outer);
    let block_i8_len = per_block * D_B;
    let poly_slice_i8_len = max_blocks * block_i8_len;
    let row_i8_len = role_subcolumns * num_digits_outer * D_B;
    let subcol_i8_len = num_digits_outer * D_B;

    let _span = tracing::info_span!(
        "outer_commit_device",
        ring_d = D_B,
        n_b,
        width = physical_width,
        slices = num_slices
    )
    .entered();
    let mut fill = |dst: &mut [i8]| {
        let _fill_span = tracing::info_span!(
            "outer_commit_device_fill",
            slices = num_slices,
            polys = inner_rows.len(),
            width = physical_width,
            ring_d = D_B,
        )
        .entered();
        debug_assert_eq!(dst.len(), num_slices * physical_width * D_B);
        let mut work = Vec::with_capacity(num_slices * inner_rows.len());
        for (slice_idx, slice_dst) in dst.chunks_exact_mut(physical_width * D_B).enumerate() {
            for (poly_idx, poly_dst) in slice_dst.chunks_exact_mut(poly_slice_i8_len).enumerate() {
                work.push((slice_idx, poly_idx, poly_dst));
            }
        }
        let fill_item = |(slice_idx, poly_idx, poly_dst): (usize, usize, &mut [i8])| {
            let range = &block_ranges[slice_idx];
            let poly_rings = inner_rows[poly_idx];
            let live_len = range.len() * block_i8_len;
            let (live_dst, pad_dst) = poly_dst.split_at_mut(live_len);
            for (block_offset, block_dst) in live_dst.chunks_exact_mut(block_i8_len).enumerate() {
                let block_idx = range.start + block_offset;
                let block_rows = &poly_rings[block_idx * n_a..(block_idx + 1) * n_a];
                if block_rows.iter().all(CyclotomicRing::is_zero) {
                    // Device digit buffers are reused across proofs without re-zeroing.
                    block_dst.fill(0);
                    continue;
                }
                for (row, row_dst) in block_rows
                    .iter()
                    .zip(block_dst.chunks_exact_mut(row_i8_len))
                {
                    let (subcolumns, remainder) = row.coefficients().as_chunks::<D_B>();
                    debug_assert!(remainder.is_empty());
                    for (coefficients, subcol_dst) in subcolumns
                        .iter()
                        .zip(row_dst.chunks_exact_mut(subcol_i8_len))
                    {
                        akita_algebra::balanced_decompose_coefficients_pow2_i8_into(
                            coefficients,
                            subcol_dst,
                            &decompose_params,
                        );
                    }
                }
            }
            if !pad_dst.is_empty() {
                pad_dst.fill(0);
            }
        };
        #[cfg(feature = "parallel")]
        if work.len() > 1 {
            // Dedicated scoped threads avoid waiting behind saturated Rayon workers.
            let queue = Mutex::new(work.into_iter());
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..8usize.min(num_slices * inner_rows.len()))
                    .map(|_| {
                        let (queue, fill_item) = (&queue, &fill_item);
                        scope.spawn(move || loop {
                            let next = queue.lock().unwrap_or_else(PoisonError::into_inner).next();
                            let Some(item) = next else {
                                break;
                            };
                            fill_item(item);
                        })
                    })
                    .collect();
                let mut panic_payload = None;
                for handle in handles {
                    if let Err(payload) = handle.join() {
                        panic_payload.get_or_insert(payload);
                    }
                }
                if let Some(payload) = panic_payload {
                    std::panic::resume_unwind(payload);
                }
            });
            return;
        }
        for item in work {
            fill_item(item);
        }
    };

    let residues = match device.mat_vec(n_b, physical_width, &tasks, &mut fill) {
        Ok(residues) => residues,
        Err(error) => {
            tracing::warn!(%error, "device outer commitment mat-vec failed; using the host");
            return Ok(None);
        }
    };

    let row_len = Q128_NUM_PRIMES * D_B;
    let expected_len = num_slices
        .checked_mul(n_b)
        .and_then(|n| n.checked_mul(row_len))
        .ok_or_else(|| AkitaError::Internal("outer device residue count overflow".into()))?;
    if residues.len() != expected_len {
        return Err(AkitaError::Internal(
            "device outer commitment returned an unexpected residue count".into(),
        ));
    }
    residues
        .chunks_exact(row_len)
        .map(|chunk| lift_row_residues::<F, D_B>(chunk, params))
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}
