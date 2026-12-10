use std::ops::Range;

use akita_algebra::ring::ResidueKernelPoint;
use akita_error::AkitaError;
use jolt_field::solinas::parallel::*;
use jolt_field::{ExtField, Field, MulBaseUnreduced, Unreduced, Zero};

/// One family of setup-matrix rows read as per-column ring slices borrowed
/// from the materialized store.
pub(super) struct SetupRows<'a, F: Field> {
    pub(super) rows: Vec<&'a [F]>,
    pub(super) ring_d: usize,
}

impl<F: Field> SetupRows<'_, F> {
    #[cfg(test)]
    pub(super) fn ring_slice(&self, row: usize, col: usize) -> Result<&[F], AkitaError> {
        self.rows
            .get(row)
            .and_then(|row| row.get(col * self.ring_d..(col + 1) * self.ring_d))
            .ok_or_else(|| {
                AkitaError::Internal(
                    "setup family row or ring column is outside its compiled storage".into(),
                )
            })
    }
}

#[cfg(test)]
pub(super) fn contract_setup_columns<F, E>(
    family: &SetupRows<'_, F>,
    columns: Range<usize>,
    row_weights: &[(usize, Vec<E>)],
    batch_count: usize,
    value_width: usize,
    contract: impl Fn(&[F]) -> Result<Vec<E>, AkitaError> + Sync,
) -> Result<SetupColumnValues<E>, AkitaError>
where
    F: Field,
    E: Field,
{
    if batch_count == 0
        || value_width == 0
        || row_weights
            .iter()
            .any(|(_, weights)| weights.len() != batch_count)
    {
        return Err(AkitaError::Internal(
            "setup column weight batches are malformed".into(),
        ));
    }
    let column_count = columns.len();
    let output_len = column_count
        .checked_mul(batch_count)
        .and_then(|len| len.checked_mul(value_width))
        .ok_or_else(|| {
            AkitaError::Internal("contracted setup column batch size overflow".into())
        })?;
    let mut values = vec![E::zero(); output_len];
    cfg_chunks_mut!(&mut values, batch_count * value_width)
        .enumerate()
        .try_for_each(|(column_offset, output)| -> Result<(), AkitaError> {
            let column = columns.start.checked_add(column_offset).ok_or_else(|| {
                AkitaError::Internal("contracted setup column offset overflow".into())
            })?;
            for (row, weights) in row_weights {
                let contracted = contract(family.ring_slice(*row, column)?)?;
                if contracted.len() != value_width {
                    return Err(AkitaError::Internal(
                        "setup column contraction width mismatch".into(),
                    ));
                }
                for (batch, &weight) in weights.iter().enumerate() {
                    if weight.is_zero() {
                        continue;
                    }
                    let destination = output
                        .get_mut(batch * value_width..(batch + 1) * value_width)
                        .ok_or_else(|| {
                            AkitaError::Internal(
                                "setup contraction batch has no output destination".into(),
                            )
                        })?;
                    for (accumulator, &value) in destination.iter_mut().zip(&contracted) {
                        *accumulator += weight * value;
                    }
                }
            }
            Ok(())
        })?;
    Ok(SetupColumnValues {
        batch_count,
        column_count,
        value_width,
        values,
    })
}

type ActiveSetupRow<'a, F, E> = (&'a [F], &'a [E]);

fn collect_active_rows<'a, F: Field, E: Field>(
    family: &SetupRows<'a, F>,
    columns_end: usize,
    row_weights: &'a [(usize, Vec<E>)],
) -> Result<Vec<ActiveSetupRow<'a, F, E>>, AkitaError> {
    let required_row_len = columns_end
        .checked_mul(family.ring_d)
        .ok_or_else(|| AkitaError::Internal("contracted setup column extent overflow".into()))?;
    let mut active_rows = Vec::with_capacity(row_weights.len());
    for (row, weights) in row_weights {
        let row_slice = family.rows.get(*row).copied().ok_or_else(|| {
            AkitaError::Internal(
                "setup family row or ring column is outside its compiled storage".into(),
            )
        })?;
        if row_slice.len() < required_row_len {
            return Err(AkitaError::Internal(
                "setup family row or ring column is outside its compiled storage".into(),
            ));
        }
        if weights.iter().any(|weight| !weight.is_zero()) {
            active_rows.push((row_slice, weights.as_slice()));
        }
    }
    Ok(active_rows)
}

/// Scalar alpha-power contraction `sum_r weight[r, batch] * <alpha_pows, M[r, col]>`.
pub(super) fn contract_setup_alpha_columns<F, E>(
    family: &SetupRows<'_, F>,
    columns: Range<usize>,
    row_weights: &[(usize, Vec<E>)],
    batch_count: usize,
    alpha_pows: &[E],
) -> Result<SetupColumnValues<E>, AkitaError>
where
    F: Field,
    E: Field + MulBaseUnreduced<F>,
{
    const TILE_COLS: usize = 32;
    let ring_d = family.ring_d;
    if batch_count == 0
        || ring_d == 0
        || alpha_pows.len() != ring_d
        || row_weights
            .iter()
            .any(|(_, weights)| weights.len() != batch_count)
    {
        return Err(AkitaError::Internal(
            "setup column weight batches are malformed".into(),
        ));
    }
    let column_count = columns.len();
    let output_len = column_count.checked_mul(batch_count).ok_or_else(|| {
        AkitaError::Internal("contracted setup column batch size overflow".into())
    })?;
    let mut values = vec![E::zero(); output_len];
    if column_count == 0 {
        return Ok(SetupColumnValues {
            batch_count,
            column_count,
            value_width: 1,
            values,
        });
    }
    let active_rows = collect_active_rows(family, columns.end, row_weights)?;
    let tile_len = TILE_COLS.saturating_mul(batch_count).min(output_len);
    cfg_chunks_mut!(&mut values, tile_len)
        .enumerate()
        .for_each(|(tile_idx, tile_out)| {
            let tile_col_start = columns.start + tile_idx * TILE_COLS;
            let coeff_start = tile_col_start * ring_d;
            let coeff_end = (tile_col_start + tile_out.len() / batch_count) * ring_d;
            for &(row_slice, weights) in &active_rows {
                for (col_out, coeffs) in tile_out
                    .chunks_exact_mut(batch_count)
                    .zip(row_slice[coeff_start..coeff_end].chunks_exact(ring_d))
                {
                    let contracted = MulBaseUnreduced::dot_base(alpha_pows, coeffs);
                    for (dst, &weight) in col_out.iter_mut().zip(weights) {
                        if !weight.is_zero() {
                            *dst += weight * contracted;
                        }
                    }
                }
            }
        });
    Ok(SetupColumnValues {
        batch_count,
        column_count,
        value_width: 1,
        values,
    })
}

trait BaseProductSum<F: Field, E: MulBaseUnreduced<F>> {
    fn zero() -> Self;
    fn add_product(&mut self, weight: E, coefficient: F);
    fn finish(self) -> E;
}

struct DelayedBaseProductSum<E: Unreduced>(E::Product);

impl<F, E> BaseProductSum<F, E> for DelayedBaseProductSum<E>
where
    F: Field,
    E: MulBaseUnreduced<F>,
{
    #[inline(always)]
    fn zero() -> Self {
        Self(E::Product::zero())
    }

    #[inline(always)]
    fn add_product(&mut self, weight: E, coefficient: F) {
        self.0 += weight.mul_base_unreduced(coefficient);
    }

    #[inline(always)]
    fn finish(self) -> E {
        E::reduce_product(self.0)
    }
}

struct CanonicalBaseProductSum<E>(E);

impl<F, E> BaseProductSum<F, E> for CanonicalBaseProductSum<E>
where
    F: Field,
    E: MulBaseUnreduced<F>,
{
    #[inline(always)]
    fn zero() -> Self {
        Self(E::zero())
    }

    #[inline(always)]
    fn add_product(&mut self, weight: E, coefficient: F) {
        self.0 += weight.mul_base(coefficient);
    }

    #[inline(always)]
    fn finish(self) -> E {
        self.0
    }
}

/// Contract setup rows before applying the linear negacyclic residue map.
///
/// For row weights `w[r, batch]` and setup rings `M[r, column]`, this computes
/// one residue kernel for `sum_r w[r, batch] M[r, column]`. Linearity makes it
/// identical to contracting one residue kernel per row, while avoiding those
/// repeated recurrences and their temporary vectors.
pub(super) fn contract_setup_residue_columns<F, E>(
    family: &SetupRows<'_, F>,
    columns: Range<usize>,
    row_weights: &[(usize, Vec<E>)],
    batch_count: usize,
    point: &ResidueKernelPoint<E>,
) -> Result<SetupColumnValues<E>, AkitaError>
where
    F: Field,
    E: ExtField<F> + MulBaseUnreduced<F>,
{
    if E::SUM_IS_EXACT {
        contract_setup_residue_columns_with::<F, E, DelayedBaseProductSum<E>>(
            family,
            columns,
            row_weights,
            batch_count,
            point,
        )
    } else {
        contract_setup_residue_columns_with::<F, E, CanonicalBaseProductSum<E>>(
            family,
            columns,
            row_weights,
            batch_count,
            point,
        )
    }
}

fn contract_setup_residue_columns_with<F, E, A>(
    family: &SetupRows<'_, F>,
    columns: Range<usize>,
    row_weights: &[(usize, Vec<E>)],
    batch_count: usize,
    point: &ResidueKernelPoint<E>,
) -> Result<SetupColumnValues<E>, AkitaError>
where
    F: Field,
    E: ExtField<F> + MulBaseUnreduced<F>,
    A: BaseProductSum<F, E>,
{
    let ring_d = family.ring_d;
    if batch_count == 0
        || ring_d != point.dimension()
        || row_weights
            .iter()
            .any(|(_, weights)| weights.len() != batch_count)
    {
        return Err(AkitaError::Internal(
            "setup residue-column weight batches are malformed".into(),
        ));
    }
    let column_count = columns.len();
    let column_width = batch_count
        .checked_mul(ring_d)
        .ok_or_else(|| AkitaError::Internal("setup residue-column width overflow".into()))?;
    let output_len = column_count
        .checked_mul(column_width)
        .ok_or_else(|| AkitaError::Internal("setup residue-column batch size overflow".into()))?;
    let mut values = vec![E::zero(); output_len];
    if column_count == 0 {
        return Ok(SetupColumnValues {
            batch_count,
            column_count,
            value_width: ring_d,
            values,
        });
    }
    let active_rows = collect_active_rows(family, columns.end, row_weights)?;
    if active_rows.is_empty() {
        return Ok(SetupColumnValues {
            batch_count,
            column_count,
            value_width: ring_d,
            values,
        });
    }

    const MAX_TILE_COLS: usize = 8;
    #[cfg(feature = "parallel")]
    const MIN_PARALLEL_WORK: usize = 4096;
    let target_tasks = crate::opaque::sumcheck::parallel_tasks(2).max(1);
    let tile_cols = (column_count / target_tasks).clamp(1, MAX_TILE_COLS);
    let tile_out_len = tile_cols * column_width;
    let make_scratch = || {
        (
            Vec::<A>::with_capacity(tile_out_len),
            Vec::<E>::with_capacity(tile_out_len),
        )
    };
    let process_tile = |(coefficient_sums, contracted): &mut (Vec<A>, Vec<E>),
                        tile_idx: usize,
                        tile_out: &mut [E]|
     -> Result<(), AkitaError> {
        let this_cols = tile_out.len() / column_width;
        let col_start = columns.start + tile_idx * tile_cols;
        let coeff_start = col_start * ring_d;
        let strip_len = this_cols * ring_d;
        coefficient_sums.clear();
        coefficient_sums.resize_with(batch_count * strip_len, A::zero);
        for &(row_slice, weights) in &active_rows {
            let row_strip = &row_slice[coeff_start..coeff_start + strip_len];
            for (batch, &weight) in weights.iter().enumerate() {
                if weight.is_zero() {
                    continue;
                }
                let dst = &mut coefficient_sums[batch * strip_len..(batch + 1) * strip_len];
                for (acc, &coeff) in dst.iter_mut().zip(row_strip) {
                    acc.add_product(weight, coeff);
                }
            }
        }
        contracted.clear();
        contracted.extend(coefficient_sums.drain(..).map(A::finish));
        for col in 0..this_cols {
            for batch in 0..batch_count {
                let src_start = batch * strip_len + col * ring_d;
                let dst_start = (col * batch_count + batch) * ring_d;
                point.field_kernel_into(
                    &contracted[src_start..src_start + ring_d],
                    &mut tile_out[dst_start..dst_start + ring_d],
                )?;
            }
        }
        Ok(())
    };

    let tile_count = column_count.div_ceil(tile_cols);
    let total_work = column_count
        .saturating_mul(active_rows.len())
        .saturating_mul(ring_d);
    #[cfg(feature = "parallel")]
    if tile_count >= 2 && total_work >= MIN_PARALLEL_WORK {
        values
            .par_chunks_mut(tile_out_len)
            .enumerate()
            .try_for_each_init(make_scratch, |scratch, (tile_idx, tile_out)| {
                process_tile(scratch, tile_idx, tile_out)
            })?;
        return Ok(SetupColumnValues {
            batch_count,
            column_count,
            value_width: ring_d,
            values,
        });
    }
    let _ = (tile_count, total_work);
    let mut scratch = make_scratch();
    for (tile_idx, tile_out) in values.chunks_mut(tile_out_len).enumerate() {
        process_tile(&mut scratch, tile_idx, tile_out)?;
    }
    Ok(SetupColumnValues {
        batch_count,
        column_count,
        value_width: ring_d,
        values,
    })
}

pub(super) struct SetupColumnValues<E> {
    batch_count: usize,
    column_count: usize,
    value_width: usize,
    /// Column-major batches, each with one mode-owned contraction value.
    values: Vec<E>,
}

impl<E> SetupColumnValues<E> {
    pub(super) fn get(&self, batch: usize, column: usize) -> Result<&[E], AkitaError> {
        if batch >= self.batch_count || column >= self.column_count {
            return Err(AkitaError::Internal(
                "contracted setup batch or column is outside its compiled dimensions".into(),
            ));
        }
        let start = column
            .checked_mul(self.batch_count)
            .and_then(|offset| offset.checked_add(batch))
            .and_then(|index| index.checked_mul(self.value_width))
            .ok_or_else(|| AkitaError::Internal("contracted setup column start overflow".into()))?;
        let end = start
            .checked_add(self.value_width)
            .ok_or_else(|| AkitaError::Internal("contracted setup column end overflow".into()))?;
        self.values.get(start..end).ok_or_else(|| {
            AkitaError::Internal("contracted setup column range is outside its values".into())
        })
    }

    pub(super) fn get_scalar(&self, batch: usize, column: usize) -> Result<E, AkitaError>
    where
        E: Copy,
    {
        let [value] = self.get(batch, column)? else {
            return Err(AkitaError::Internal(
                "contracted scalar setup column is not a singleton".into(),
            ));
        };
        Ok(*value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_algebra::ring::residue_kernel;
    use jolt_field::{FpExt4, One, Prime32Offset99, Ring};

    type F = Prime32Offset99;
    type E = FpExt4<F>;

    fn extension(seed: u64) -> E {
        E::from_base_fn(|coordinate| F::from_u64(seed + 13 * coordinate as u64))
    }

    #[test]
    fn row_first_residue_contraction_matches_kernel_first_oracle() {
        const D: usize = 4;
        let rows = (0..3)
            .map(|row| {
                (0..2 * D)
                    .map(|index| F::from_u64(17 + 11 * row + 7 * index as u64))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let family = SetupRows {
            rows: rows.iter().map(Vec::as_slice).collect(),
            ring_d: D,
        };
        let row_weights = vec![
            (0, vec![extension(3), extension(5)]),
            (1, vec![extension(7), E::zero()]),
            (2, vec![extension(11), extension(13)]),
        ];
        let alpha = extension(19);
        let oracle = contract_setup_columns(&family, 0..2, &row_weights, 2, D, |coefficients| {
            residue_kernel::<F, E>(coefficients, alpha)
        })
        .unwrap();
        let point = ResidueKernelPoint::new(alpha, D).unwrap();
        let contracted =
            contract_setup_residue_columns(&family, 0..2, &row_weights, 2, &point).unwrap();

        assert_eq!(contracted.values, oracle.values);
    }

    #[test]
    fn tiled_contractions_match_oracle_across_tile_boundaries_and_batches() {
        const D: usize = 16;
        const COLS: usize = 301;
        let rows: Vec<Vec<F>> = (0..12)
            .map(|r| {
                (0..COLS * D)
                    .map(|i| match (r + i) % 5 {
                        0 => F::zero(),
                        1 => F::one(),
                        2 => -F::one(),
                        _ => F::from_u64(5 + 17 * r as u64 + 13 * i as u64),
                    })
                    .collect()
            })
            .collect();
        let family = SetupRows {
            rows: rows.iter().map(Vec::as_slice).collect(),
            ring_d: D,
        };
        let alpha = extension(29);
        let point = ResidueKernelPoint::new(alpha, D).unwrap();
        let alpha_pows: Vec<E> = (0..D).map(|i| extension(23 + 3 * i as u64)).collect();
        for batch in [1usize, 3] {
            let weights: Vec<_> = (0..rows.len())
                .map(|r| {
                    (
                        r,
                        (0..batch)
                            .map(|b| {
                                if r % 4 == 1 || (r + b) % 5 == 0 {
                                    E::zero()
                                } else {
                                    extension(3 + 7 * r as u64 + b as u64)
                                }
                            })
                            .collect::<Vec<_>>(),
                    )
                })
                .collect();
            for range in [0..0, 0..1, 2..COLS] {
                let oracle =
                    contract_setup_columns(&family, range.clone(), &weights, batch, D, |c| {
                        residue_kernel::<F, E>(c, alpha)
                    })
                    .unwrap();
                let tiled = contract_setup_residue_columns(&family, range, &weights, batch, &point)
                    .unwrap();
                assert_eq!(tiled.values, oracle.values);
            }
            let alpha_oracle = contract_setup_columns(&family, 2..37, &weights, batch, 1, |c| {
                Ok(vec![MulBaseUnreduced::dot_base(&alpha_pows, c)])
            })
            .unwrap();
            let alpha_tiled =
                contract_setup_alpha_columns(&family, 2..37, &weights, batch, &alpha_pows).unwrap();
            assert_eq!(alpha_tiled.values, alpha_oracle.values);
        }
    }
}
