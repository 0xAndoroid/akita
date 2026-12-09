//! Dense polynomial opening and fold operations.
//!
//! Storage is D-free; every ring-shaped operation takes the ring dimension as
//! a method const generic and views the flat coefficients at kernel entry.

use super::poly::DensePoly;
use crate::as_fp128_slice;
use crate::opaque::decompose_fold::CenteredStorage;
use crate::opaque::DecomposeFoldWitness;
use crate::sources::block_digits::{CachedDigits, DigitShape, LiveRings};
use crate::sources::poly_helpers::{
    element_partitioned_decompose_fold_witnesses, DenseDecomposeFoldInput, SignedDigitBasis,
    ValidatedSparseChallenges, DECOMPOSE_FOLD_DEVICE,
};
use akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params;
use akita_algebra::CyclotomicRing;
use akita_challenges::SparseChallenge;
use akita_error::{checked, AkitaError};
use akita_types::SubfieldMultiplierOpeningPoint;
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Field};
use std::ops::Range;

fn try_device_dense_decompose_fold<F: Field + CanonicalEncoding, const D: usize>(
    poly: &DensePoly<F>,
    live_ring_elems: usize,
    challenges: &[SparseChallenge],
    chunk_ranges: &[Range<usize>],
    num_positions_per_block: usize,
    num_digits: usize,
    log_basis: u32,
) -> Option<Result<Vec<DecomposeFoldWitness>, AkitaError>> {
    if D == 0 {
        return None;
    }
    let coeffs = as_fp128_slice(poly.field_coeffs())?;
    let device = DECOMPOSE_FOLD_DEVICE.get()?;
    let inner_width = checked::product([num_positions_per_block, num_digits])?;
    if inner_width == 0
        || chunk_ranges.is_empty()
        || live_ring_elems == 0
        || coeffs.len() < live_ring_elems.checked_mul(D)?
    {
        return None;
    }
    for range in chunk_ranges {
        if range.start > range.end || range.end > challenges.len() {
            return None;
        }
        let ring_start = range
            .start
            .checked_mul(num_positions_per_block)?
            .min(live_ring_elems);
        let ring_end = range
            .end
            .checked_mul(num_positions_per_block)?
            .min(live_ring_elems);
        if let Err(err) = ValidatedSparseChallenges::<D>::new(
            &challenges[range.clone()],
            ring_end - ring_start,
            num_positions_per_block,
        ) {
            return Some(Err(err));
        }
    }
    let mut storages: Vec<CenteredStorage> = (0..chunk_ranges.len())
        .map(|_| CenteredStorage::zeroed_rows::<D>(inner_width))
        .collect();
    let mut out_slices: Vec<&mut [i32]> = storages
        .iter_mut()
        .map(CenteredStorage::as_mut_slice)
        .collect();
    let input = DenseDecomposeFoldInput {
        coeffs,
        device_cache: Some(poly.device_cache()),
        live_ring_elems,
        ring_d: D,
        positions_per_block: num_positions_per_block,
        num_digits,
        log_basis,
        challenges,
        chunk_ranges,
    };
    // SAFETY: `DensePoly` is immutable after construction and declares `device_cache`
    // before `coeffs`, so `device_cache` is dropped strictly before `coeffs` is freed.
    let result = unsafe { device.dense_fp128_decompose_fold(&input, &mut out_slices) }?;
    Some(result.and_then(|()| {
        storages
            .into_iter()
            .map(DecomposeFoldWitness::from_centered_storage::<D>)
            .collect()
    }))
}

/// Reject a digit shape the dense fold kernels cannot run, before any cache
/// build or decomposition setup can panic on it.
fn validate_digit_shape(num_digits: usize, log_basis: u32) -> Result<(), AkitaError> {
    SignedDigitBasis::new(log_basis)?;
    if num_digits == 0 {
        return Err(AkitaError::InvalidInput(
            "dense fold digit count must be nonzero".into(),
        ));
    }
    Ok(())
}

impl<F> DensePoly<F>
where
    F: Field + CanonicalEncoding,
{
    pub(crate) fn decompose_fold_chunked<const D: usize>(
        &self,
        challenges: &[SparseChallenge],
        chunk_ranges: &[std::ops::Range<usize>],
        num_positions_per_block: usize,
        num_digits: usize,
        log_basis: u32,
    ) -> Result<Vec<DecomposeFoldWitness>, AkitaError> {
        validate_digit_shape(num_digits, log_basis)?;
        let coeffs = self.nonzero_ring_coeffs::<D>()?;
        if let Some(device_res) = try_device_dense_decompose_fold::<F, D>(
            self,
            coeffs.len(),
            challenges,
            chunk_ranges,
            num_positions_per_block,
            num_digits,
            log_basis,
        ) {
            return device_res;
        }
        let shape = DigitShape {
            num_digits,
            log_basis,
        };
        if let Some((planes, basis)) = self.digit_planes_for::<D>(num_digits, log_basis) {
            element_partitioned_decompose_fold_witnesses::<_, D>(
                &CachedDigits::new(planes, num_digits, basis)?,
                challenges,
                chunk_ranges,
                num_positions_per_block,
                shape,
            )
        } else {
            let params = BalancedDecomposePow2Params::new(num_digits, log_basis);
            element_partitioned_decompose_fold_witnesses::<_, D>(
                &LiveRings {
                    coeffs,
                    params: &params,
                    basis: SignedDigitBasis::new(log_basis)?,
                },
                challenges,
                chunk_ranges,
                num_positions_per_block,
                shape,
            )
        }
    }

    pub(crate) fn fold_blocks<const D: usize>(
        &self,
        scalars: &[F],
        num_positions_per_block: usize,
    ) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError> {
        let coeffs = self.nonzero_ring_coeffs::<D>()?;
        let n = coeffs.len();
        let num_live_blocks = self.num_ring_elems_at(D).div_ceil(num_positions_per_block);
        Ok(cfg_into_iter!(0..num_live_blocks)
            .map(|i| {
                let start = (i * num_positions_per_block).min(n);
                let end = (start + num_positions_per_block).min(n);
                let block = &coeffs[start..end];
                let mut acc = CyclotomicRing::<F, D>::zero();
                for (b_j, &a_j) in block.iter().zip(scalars.iter()) {
                    b_j.scale_accumulate_into(&mut acc, a_j);
                }
                acc
            })
            .collect())
    }

    pub(crate) fn fold_blocks_ring<const D: usize>(
        &self,
        scalars: &[CyclotomicRing<F, D>],
        num_positions_per_block: usize,
    ) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError> {
        let coeffs = self.nonzero_ring_coeffs::<D>()?;
        let n = coeffs.len();
        let num_live_blocks = self.num_ring_elems_at(D).div_ceil(num_positions_per_block);
        Ok(cfg_into_iter!(0..num_live_blocks)
            .map(|i| {
                let start = (i * num_positions_per_block).min(n);
                let end = (start + num_positions_per_block).min(n);
                let block = &coeffs[start..end];
                let mut acc = CyclotomicRing::<F, D>::zero();
                for (b_j, &a_j) in block.iter().zip(scalars.iter()) {
                    b_j.mul_accumulate_sparse_rhs_into(&a_j, &mut acc);
                }
                acc
            })
            .collect())
    }

    pub(crate) fn evaluate_and_fold<const D: usize>(
        &self,
        live_block_weights: &[F],
        position_weights: &[F],
        num_positions_per_block: usize,
    ) -> Result<(CyclotomicRing<F, D>, Vec<CyclotomicRing<F, D>>), AkitaError> {
        Ok(crate::sources::poly_helpers::fused_evaluate_and_fold_base(
            self.fold_blocks::<D>(position_weights, num_positions_per_block)?,
            live_block_weights,
        ))
    }

    pub(crate) fn evaluate_and_fold_subfield<const D: usize>(
        &self,
        multipliers: &SubfieldMultiplierOpeningPoint<F>,
        num_positions_per_block: usize,
    ) -> Result<(CyclotomicRing<F, D>, Vec<CyclotomicRing<F, D>>), AkitaError> {
        let position_weights = multipliers.materialize_position_rings::<D>()?;
        let live_block_weights = multipliers.materialize_fold_rings::<D>()?;
        Ok(
            crate::sources::poly_helpers::fused_evaluate_and_fold_materialized(
                self.fold_blocks_ring(&position_weights, num_positions_per_block)?,
                &live_block_weights,
            ),
        )
    }

    #[tracing::instrument(skip_all, name = "DensePoly::decompose_fold")]
    pub(crate) fn decompose_fold<const D: usize>(
        &self,
        challenges: &[SparseChallenge],
        num_positions_per_block: usize,
        num_digits: usize,
        log_basis: u32,
    ) -> Result<DecomposeFoldWitness, AkitaError> {
        self.decompose_fold_chunked::<D>(
            challenges,
            std::slice::from_ref(&(0..challenges.len())),
            num_positions_per_block,
            num_digits,
            log_basis,
        )?
        .into_iter()
        .next()
        .ok_or_else(|| AkitaError::InvalidInput("dense fold produced no chunk".into()))
    }
}
