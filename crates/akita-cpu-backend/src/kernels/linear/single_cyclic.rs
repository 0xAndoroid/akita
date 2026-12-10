use super::fused_quotients::{cyclic_matrix_limbs, unpack_device_cyclic_rings};
use super::*;
use crate::arithmetic::CyclicNttBaseView;

fn try_device_single_i8_ntt<F: Field + CanonicalEncoding, const K: usize, const D: usize>(
    base: &CyclicNttBaseView<'_, K, D>,
    num_rows: usize,
    num_cols: usize,
    vec: &[[i8; D]],
    log_basis: u32,
) -> Option<Result<Vec<CyclotomicRing<F, D>>, AkitaError>> {
    let device = CYCLIC_QUOTIENT_DEVICE.get()?;
    if num_rows == 0 || num_cols == 0 || vec.len() < num_cols {
        return None;
    }
    let digit_bound = balanced_digit_abs_bound(log_basis);
    if safe_crt_chunk_width::<F, i32, K, D>(base.params, num_cols, digit_bound)? < num_cols {
        return None;
    }
    let (primes, fwd_twiddles, matrix_limbs) = cyclic_matrix_limbs(base, num_rows, num_cols)?;
    let input = SingleI8NttInput {
        ring_d: D,
        num_primes: K,
        num_rows,
        width: num_cols,
        primes: &primes,
        fwd_twiddles: &fwd_twiddles,
        matrix_limbs,
        matrix_backing_bytes: base.backing_bytes,
        matrix_device_cache: base.device_cache,
        digits_flat: vec[..num_cols].as_flattened(),
        digit_bound,
    };
    // SAFETY: when `matrix_backing_bytes` is `Some`, the matrix view borrows its
    // PageAlignedBuffer, which guarantees 16 KiB alignment and destroys the cached value
    // before mutating or freeing its pages.
    let result = unsafe { device.single_i8_ntt(&input) }?;
    Some(
        result
            .and_then(|limbs| unpack_device_cyclic_rings::<F, K, D>(&limbs, num_rows, base.params)),
    )
}

fn slice_matrix_rows<'a, T>(
    flat: &'a [T],
    num_rows: usize,
    num_cols: usize,
    domain: &str,
) -> Result<Vec<&'a [T]>, AkitaError> {
    let required = num_rows
        .checked_mul(num_cols)
        .ok_or_else(|| AkitaError::InvalidSetup(format!("{domain} NTT matrix extent overflow")))?;
    if flat.len() < required {
        return Err(AkitaError::InvalidSetup(format!(
            "{domain} NTT matrix needs {required} elements, got {}",
            flat.len()
        )));
    }
    Ok((0..num_rows)
        .map(|i| &flat[i * num_cols..(i + 1) * num_cols])
        .collect())
}

macro_rules! for_crt_profile {
    ($slot:expr, |$base:ident| $body:block) => {
        if const { crt_profile_selectable::<F>(CrtNttProfile::Q32) } {
            if let Some($base) = $slot.q32_base() {
                $body
            }
        }
        if const { crt_profile_selectable::<F>(CrtNttProfile::Q64) } {
            if let Some($base) = $slot.q64_base() {
                $body
            }
        }
        if const { crt_profile_selectable::<F>(CrtNttProfile::Q128) } {
            if let Some($base) = $slot.q128_base() {
                $body
            }
        }
    };
}

/// Column-tiled mat-vec for a single pre-decomposed i8 digit vector.
///
/// Same tiling strategy as [`mat_vec_mul_ntt_blocks_i8`] but for a single
/// input vector of i8 digit planes (already decomposed with `log_basis <= 8`).
/// Tiles the matrix columns to keep each tile in L2, eliminating the full `ntt_vec`
/// materialization of the non-tiled path.
/// Tile width is auto-computed from ring parameters and target L2 cache size.
#[tracing::instrument(skip_all, name = "mat_vec_mul_ntt_single_i8")]
pub(crate) fn mat_vec_mul_ntt_single_i8<F: Field + CanonicalEncoding, const D: usize>(
    slot: &PreparedNttCache<D>,
    num_rows: usize,
    num_cols: usize,
    vec: &[[i8; D]],
    log_basis: u32,
) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError> {
    validate_i8_log_basis(log_basis)?;
    for_crt_profile!(slot, |base| {
        let neg = base
            .negacyclic()
            .ok_or_else(|| AkitaError::InvalidSetup("negacyclic NTT domain not prepared".into()))?;
        validate_digit_rows_for_log_basis_parallel(
            vec,
            num_cols.min(vec.len()),
            log_basis,
            "for single predecomposed digit mat-vec",
        )?;
        let rows = slice_matrix_rows(neg, num_rows, num_cols, "negacyclic")?;
        return mat_vec_mul_single_i8_with_params(&rows, vec, log_basis, base.params());
    });
    validate_digit_rows_for_log_basis(
        vec,
        num_cols.min(vec.len()),
        log_basis,
        "for single predecomposed digit mat-vec",
    )?;
    Err(AkitaError::InvalidSetup(
        "signed-i8 matvec requires a base-profile NTT cache".into(),
    ))
}

/// Cyclic-domain variant of [`mat_vec_mul_ntt_single_i8`].
#[tracing::instrument(skip_all, name = "mat_vec_mul_ntt_single_i8_cyclic")]
pub(crate) fn mat_vec_mul_ntt_single_i8_cyclic<F: Field + CanonicalEncoding, const D: usize>(
    slot: &PreparedNttCache<D>,
    num_rows: usize,
    num_cols: usize,
    vec: &[[i8; D]],
    log_basis: u32,
) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError> {
    validate_i8_log_basis(log_basis)?;
    validate_digit_rows_for_log_basis(
        vec,
        num_cols.min(vec.len()),
        log_basis,
        "for cyclic single predecomposed digit mat-vec",
    )?;
    if const { crt_profile_selectable::<F>(CrtNttProfile::Q32) } {
        if let Some(base) = slot.q32_base() {
            let cyc = base
                .cyclic()
                .ok_or_else(|| AkitaError::InvalidSetup("cyclic NTT domain not prepared".into()))?;
            let rows: Vec<&[_]> = (0..num_rows)
                .map(|i| &cyc[i * num_cols..(i + 1) * num_cols])
                .collect();
            return mat_vec_mul_single_i8_cyclic_with_params(&rows, vec, log_basis, base.params());
        }
    }
    if const { crt_profile_selectable::<F>(CrtNttProfile::Q64) } {
        if let Some(base) = slot.q64_base() {
            let cyc = base
                .cyclic()
                .ok_or_else(|| AkitaError::InvalidSetup("cyclic NTT domain not prepared".into()))?;
            let rows: Vec<&[_]> = (0..num_rows)
                .map(|i| &cyc[i * num_cols..(i + 1) * num_cols])
                .collect();
            return mat_vec_mul_single_i8_cyclic_with_params(&rows, vec, log_basis, base.params());
        }
    }
    if const { crt_profile_selectable::<F>(CrtNttProfile::Q128) } {
        if let Some(base) = slot.q128_base() {
            let cyc = base
                .cyclic()
                .ok_or_else(|| AkitaError::InvalidSetup("cyclic NTT domain not prepared".into()))?;
            let rows: Vec<&[_]> = (0..num_rows)
                .map(|i| &cyc[i * num_cols..(i + 1) * num_cols])
                .collect();
            return mat_vec_mul_single_i8_cyclic_with_params(&rows, vec, log_basis, base.params());
        }
    }
    Err(AkitaError::InvalidSetup(
        "cyclic NTT domain not prepared".into(),
    ))
}

#[tracing::instrument(skip_all, name = "mat_vec_mul_ntt_single_i8_cyclic_prover")]
pub(crate) fn mat_vec_mul_ntt_single_i8_cyclic_prover<
    'a,
    F: Field + CanonicalEncoding,
    const D: usize,
>(
    slot: impl Into<CyclicNttSlot<'a, D>>,
    num_rows: usize,
    num_cols: usize,
    vec: &[[i8; D]],
    log_basis: u32,
) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError> {
    let slot = slot.into();
    validate_i8_log_basis(log_basis)?;
    for_crt_profile!(slot, |base| {
        if let Some(res) =
            try_device_single_i8_ntt::<F, _, D>(&base, num_rows, num_cols, vec, log_basis)
        {
            return res;
        }
        validate_digit_rows_for_log_basis_parallel(
            vec,
            num_cols.min(vec.len()),
            log_basis,
            "for cyclic single predecomposed digit mat-vec",
        )?;
        let rows = slice_matrix_rows(base.cyclic, num_rows, num_cols, "cyclic")?;
        return mat_vec_mul_single_i8_cyclic_with_params(&rows, vec, log_basis, base.params);
    });
    validate_digit_rows_for_log_basis_parallel(
        vec,
        num_cols.min(vec.len()),
        log_basis,
        "for cyclic single predecomposed digit mat-vec",
    )?;
    Err(AkitaError::InvalidSetup(
        "cyclic NTT domain not prepared".into(),
    ))
}

pub(super) fn mat_vec_mul_single_i8_with_params<
    F: Field + CanonicalEncoding,
    W: PrimeWidth,
    const K: usize,
    const D: usize,
>(
    ntt_mat: &[&[CyclotomicCrtNtt<W, K, D>]],
    vec: &[[i8; D]],
    log_basis: u32,
    params: &CrtNttParamSet<W, K, D>,
) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError> {
    let n_a = ntt_mat.len();
    let inner_width = ntt_mat.first().map_or(0, |row| row.len());
    if inner_width == 0 || n_a == 0 {
        return Ok(vec![CyclotomicRing::<F, D>::zero(); n_a]);
    }

    let vec_len = vec.len().min(inner_width);
    if vec_len == 0 {
        return Ok(vec![CyclotomicRing::<F, D>::zero(); n_a]);
    }
    let digit_bound = balanced_digit_abs_bound(log_basis);
    let lut = DigitMontLut::<W, K>::new_with_digit_bound(params, digit_bound);
    debug_assert!(
        digit_rows_within_digit_bound::<D>(vec, vec_len, digit_bound),
        "single digit vector contains digits outside its log_basis range"
    );
    let chunk_width =
        safe_crt_chunk_width::<F, W, K, D>(params, vec_len, digit_bound).ok_or_else(|| {
            AkitaError::InvalidSetup("single i8 CRT capacity cannot fit a single term".into())
        })?;
    Ok(drive_single_chunked_matvec(
        n_a,
        vec_len,
        chunk_width,
        base_tile_width::<W, K, D>(n_a),
        chunk_width,
        params,
        |accs, start, end| {
            let mut scratch = I8ColumnScratch::<W, K, D>::new();
            accumulate_i8_columns::<W, K, D, true>(
                accs,
                ntt_mat,
                start,
                &vec[start..end],
                params,
                &lut,
                &mut scratch,
            );
        },
        |acc, params| acc.to_ring(params),
    ))
}

pub(super) fn mat_vec_mul_single_i8_cyclic_with_params<
    F: Field + CanonicalEncoding,
    W: PrimeWidth,
    const K: usize,
    const D: usize,
>(
    ntt_mat: &[&[CyclotomicCrtNtt<W, K, D>]],
    vec: &[[i8; D]],
    log_basis: u32,
    params: &CrtNttParamSet<W, K, D>,
) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError> {
    let n_a = ntt_mat.len();
    let inner_width = ntt_mat.first().map_or(0, |row| row.len());
    if inner_width == 0 || n_a == 0 {
        return Ok(vec![CyclotomicRing::<F, D>::zero(); n_a]);
    }

    let vec_len = vec.len().min(inner_width);
    if vec_len == 0 {
        return Ok(vec![CyclotomicRing::<F, D>::zero(); n_a]);
    }
    let digit_bound = balanced_digit_abs_bound(log_basis);
    let lut = DigitMontLut::<W, K>::new_with_digit_bound(params, digit_bound);
    debug_assert!(
        digit_rows_within_digit_bound::<D>(vec, vec_len, digit_bound),
        "single cyclic digit vector contains digits outside its log_basis range"
    );
    let chunk_width =
        safe_crt_chunk_width::<F, W, K, D>(params, vec_len, digit_bound).ok_or_else(|| {
            AkitaError::InvalidSetup("cyclic i8 CRT capacity cannot fit a single term".into())
        })?;
    Ok(drive_single_chunked_matvec(
        n_a,
        vec_len,
        chunk_width,
        base_tile_width::<W, K, D>(n_a),
        chunk_width,
        params,
        |accs, start, end| {
            let mut ntt_d = CyclotomicCrtNtt::<W, K, D>::zero();
            for (j, digit) in vec[start..end].iter().enumerate() {
                if is_zero_plane(digit) {
                    continue;
                }
                ntt_d.assign_i8_cyclic_with_lut(digit, params, &lut);
                for (acc, mat_row) in accs.iter_mut().zip(ntt_mat.iter()) {
                    accumulate_pointwise_product_into(acc, &mat_row[start + j], &ntt_d, params);
                }
            }
        },
        |acc, params| acc.to_ring_cyclic(params),
    ))
}
