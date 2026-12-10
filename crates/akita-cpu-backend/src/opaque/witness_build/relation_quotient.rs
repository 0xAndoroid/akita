//! Consumer-owned construction of the ring-relation quotient witness R.

use super::compression_witness::{CompressionSourceId, CompressionWitnessMaterialization};
use super::finalize::PreparedRingSwitchGroup;
use crate::commitment::for_each_outer_slice_input;
use crate::kernels::linear::MultiSliceBPlan;
use crate::opaque::sumcheck::parallel_tasks;
use crate::opaque::RelationQuotientRow;
use crate::opaque::RingSwitchRelationView;
use crate::opaque::{
    FoldARows, FoldRelationOutput, OperationCtx, RingSwitchProveBackend, RingSwitchRelationKernel,
    RingSwitchRelationPlan, RuntimeRingSwitchProveBackend,
};
use crate::validation::validate_i8_setup_log_basis;
use akita_algebra::CyclotomicRing;
use akita_challenges::{Challenges, SparseChallenge};
use akita_error::AkitaError;
use akita_params::{
    CommitmentRingDims, CommitmentSliceGeometry, CommittedGroupParams, RelationRowGeometry,
};
use akita_serialization::AkitaSerialize;
use akita_types::{OpeningFamily, RingRelationGroupOpening, RingVec};
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Field, Ring};
use std::ops::Range;

#[cfg(test)]
std::thread_local! {
    static MULTI_GROUP_QUOTIENT_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_multi_group_quotient_calls() {
    MULTI_GROUP_QUOTIENT_CALLS.set(0);
}

#[cfg(test)]
pub(crate) fn multi_group_quotient_calls() -> usize {
    MULTI_GROUP_QUOTIENT_CALLS.get()
}

#[inline(always)]
fn accumulate_slice_small_signed<F: Field + Ring>(dst: &mut [F], src: &[F], coeff: i64) {
    match coeff {
        1 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += s;
            }
        }
        -1 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d -= s;
            }
        }
        2 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += s;
                *d += s;
            }
        }
        -2 => {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d -= s;
                *d -= s;
            }
        }
        0 => {}
        _ => {
            let factor = F::from_i64(coeff);
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += s * factor;
            }
        }
    }
}

/// Batch block-major A-row products (`CYCLIC = true` computes mod `X^D - 1`;
/// `CYCLIC = false` computes the high-half overflow) and an optional high-half
/// consistency product in one challenge traversal.
fn parallel_accumulate_a_rows<F, const D: usize, const CYCLIC: bool>(
    challenges: &Challenges,
    relation_rows: &[CyclotomicRing<F, D>],
    row_rank: usize,
    consistency_rows: Option<&[CyclotomicRing<F, D>]>,
) -> Result<Vec<[F; D]>, AkitaError>
where
    F: Field + CanonicalEncoding + AkitaSerialize + Ring + Send + Sync,
{
    let challenge_count = challenges.len();
    let expected_relation_rows = challenge_count.checked_mul(row_rank).ok_or_else(|| {
        AkitaError::Internal("relation quotient challenge row extent overflow".into())
    })?;
    if row_rank == 0
        || relation_rows.len() != expected_relation_rows
        || consistency_rows.is_some_and(|rows| rows.len() < challenge_count)
    {
        return Err(AkitaError::Internal(
            "relation quotient row rank or row counts differ from the accumulation plan".into(),
        ));
    }
    if challenges.as_slice().iter().any(|challenge| {
        challenge.positions.len() != challenge.coeffs.len()
            || challenge
                .positions
                .iter()
                .any(|&position| position as usize >= D)
    }) {
        return Err(AkitaError::InvalidInput(
            "relation sparse challenge positions exceed the ring or mismatch coefficients".into(),
        ));
    }
    let output_rows = row_rank
        .checked_add(usize::from(consistency_rows.is_some()))
        .ok_or_else(|| {
            AkitaError::Internal("relation quotient accumulation output rank overflow".into())
        })?;
    if challenge_count == 0 {
        return Ok(vec![[F::zero(); D]; output_rows]);
    }
    let num_tasks = parallel_tasks(1).min(challenge_count).max(1);
    let chunk_size = challenge_count.div_ceil(num_tasks);
    let challenge_slice = challenges.as_slice();
    let mut partials: Vec<Vec<[F; D]>> = cfg_into_iter!(0..num_tasks)
        .map(|task| {
            let chunk_start = task * chunk_size;
            let chunk_end = (chunk_start + chunk_size).min(challenge_count);
            let mut acc = vec![[F::zero(); D]; output_rows];
            for challenge_index in chunk_start..chunk_end {
                let start = challenge_index * row_rank;
                add_sparse_ring_products::<F, D, CYCLIC>(
                    &mut acc,
                    &challenge_slice[challenge_index],
                    &relation_rows[start..start + row_rank],
                    consistency_rows.map(|rows| &rows[challenge_index]),
                );
            }
            acc
        })
        .collect();
    let mut iter = partials.drain(..);
    let mut output = iter
        .next()
        .unwrap_or_else(|| vec![[F::zero(); D]; output_rows]);
    for partial in iter {
        for (left_row, right_row) in output.iter_mut().zip(partial) {
            for (left, right) in left_row.iter_mut().zip(right_row) {
                *left += right;
            }
        }
    }
    Ok(output)
}

#[inline(always)]
fn add_sparse_ring_products<F: Field + Ring, const D: usize, const CYCLIC: bool>(
    outputs: &mut [[F; D]],
    challenge: &SparseChallenge,
    relation_rows: &[CyclotomicRing<F, D>],
    consistency: Option<&CyclotomicRing<F, D>>,
) {
    let (consistency_out, a_outputs) = if consistency.is_some() {
        let Some((first, rest)) = outputs.split_first_mut() else {
            return;
        };
        (Some(first), rest)
    } else {
        (None, outputs)
    };
    let positions = &challenge.positions;
    let coeffs = &challenge.coeffs;
    if let (Some(output), Some(ring)) = (consistency_out, consistency) {
        let ring_coeffs = ring.coefficients();
        for (&position, &coefficient) in positions.iter().zip(coeffs.iter()) {
            let position = position as usize;
            let coefficient = i64::from(coefficient);
            if let (Some(dst), Some(src)) =
                (output.get_mut(..position), ring_coeffs.get(D - position..))
            {
                accumulate_slice_small_signed(dst, src, coefficient);
            }
        }
    }
    // Keep one `(output, ring)` pair hot in L1 across all sparse positions.
    for (output, ring) in a_outputs.iter_mut().zip(relation_rows) {
        let ring_coeffs = ring.coefficients();
        for (&position, &coefficient) in positions.iter().zip(coeffs.iter()) {
            let position = position as usize;
            let coefficient = i64::from(coefficient);
            if let (Some(hi_dst), Some(hi_src)) =
                (output.get_mut(..position), ring_coeffs.get(D - position..))
            {
                accumulate_slice_small_signed(hi_dst, hi_src, coefficient);
            }
            if CYCLIC {
                if let (Some(lo_dst), Some(lo_src)) =
                    (output.get_mut(position..), ring_coeffs.get(..D - position))
                {
                    accumulate_slice_small_signed(lo_dst, lo_src, coefficient);
                }
            }
        }
    }
}

/// Relation quotient `r` returned by [`compute_multi_group_relation_quotient`].
///
/// Each row retains the native dimension of its relation family. This is the
/// D-free orchestration boundary between the role-local quotient kernels and
/// the flat recursive witness.
#[derive(Clone)]
pub(crate) struct RelationQuotientOutput<F: Field> {
    rows: Vec<RelationQuotientRow<F>>,
}

impl<F: Field> RelationQuotientOutput<F> {
    fn from_slots(slots: Vec<Option<RelationQuotientRow<F>>>) -> Result<Self, AkitaError> {
        let mut rows = Vec::with_capacity(slots.len());
        for (index, row) in slots.into_iter().enumerate() {
            rows.push(row.ok_or_else(|| {
                AkitaError::Internal(format!("relation quotient row {index} was not built"))
            })?);
        }
        Ok(Self { rows })
    }

    fn row_from_ring<const D: usize>(
        ring: CyclotomicRing<F, D>,
    ) -> Result<RelationQuotientRow<F>, AkitaError> {
        RelationQuotientRow::new(
            RelationRowGeometry::native(D)?,
            ring.coefficients().to_vec(),
        )
    }

    fn from_physical_coordinates(
        geometry: RelationRowGeometry,
        coeffs: Vec<F>,
    ) -> Result<RelationQuotientRow<F>, AkitaError> {
        RelationQuotientRow::new(geometry, coeffs)
    }

    pub(crate) fn rows(&self) -> &[RelationQuotientRow<F>] {
        &self.rows
    }
}

fn ring_from_flat_y<F: Field, const D: usize>(
    y: &RingVec<F>,
    offset: usize,
) -> Result<CyclotomicRing<F, D>, AkitaError> {
    let end = offset
        .checked_add(D)
        .ok_or_else(|| AkitaError::Internal("relation RHS ring coordinate end overflow".into()))?;
    let coeffs: [F; D] = y
        .coeffs()
        .get(offset..end)
        .ok_or_else(|| {
            AkitaError::Internal("relation RHS ring coordinate range is out of bounds".into())
        })?
        .try_into()
        .map_err(|error| {
            AkitaError::Internal(format!(
                "relation RHS ring coordinate conversion failed: {error}"
            ))
        })?;
    Ok(CyclotomicRing::from_coefficients(coeffs))
}

pub(super) fn quotient_from_cyclic_and_reduced<F: Field, const D: usize>(
    cyclic: &CyclotomicRing<F, D>,
    reduced: &CyclotomicRing<F, D>,
) -> CyclotomicRing<F, D> {
    let cyc_c = cyclic.coefficients();
    let red_c = reduced.coefficients();
    let quotient = std::array::from_fn(|k| (cyc_c[k] - red_c[k]).half());
    CyclotomicRing::from_coefficients(quotient)
}

fn compute_group_a_relation_quotients<F, O, const D: usize>(
    opening_ctx: &OperationCtx<'_, F, O>,
    group: &PreparedRingSwitchGroup<F>,
    group_opening: &RingRelationGroupOpening<F>,
) -> Result<(RelationQuotientRow<F>, Vec<RelationQuotientRow<F>>), AkitaError>
where
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize + Ring,
    O: RingSwitchProveBackend<F, D>
        + crate::opaque::FoldRelationKernel<crate::opaque::CpuAcceptedFold<F>, F, D>,
{
    if group.role_dims.d_a() != D {
        return Err(AkitaError::Internal(format!(
            "A quotient role dimension mismatch: expected {}, actual {D}",
            group.role_dims.d_a(),
        )));
    }
    let n_a = group.params.a_rows_len();
    let inner_width = group.params.a_col_len();
    let challenges = group_opening.ambient_a_challenges();
    let recomposed_inner_rows = group
        .recomposed_inner_rows
        .as_ring_slice::<D>()
        .map_err(|_| AkitaError::Internal("recomposed inner row ring storage is invalid".into()))?;
    if group.fold.response_coefficient_len() != inner_width * D {
        return Err(AkitaError::Internal(
            "A-relation fold response extent differs from the inner width".into(),
        ));
    }
    let (evaluation_trace, consistency_rows, packing_product) = match &group.folded_opening {
        OpeningFamily::EvaluationTrace(e_folded)
            if group_opening.coefficient_packing_geometry().is_none() =>
        {
            (
                Some((
                    group_opening.evaluation_trace_multiplier_point()?,
                    group.params.num_positions_per_block(),
                    group.params.num_digits_inner(),
                    group.params.log_basis_inner(),
                )),
                Some(e_folded.as_ring_slice::<D>().map_err(|_| {
                    AkitaError::Internal("folded E row ring storage is invalid".into())
                })?),
                None,
            )
        }
        OpeningFamily::SubringCoefficientPacking(product)
            if Some(product.geometry()) == group_opening.coefficient_packing_geometry() =>
        {
            (None, None, Some(product))
        }
        _ => {
            return Err(AkitaError::Internal(
                "relation quotient opening method and witness disagree".into(),
            ))
        }
    };
    let plan = crate::opaque::ValidatedFoldRelationPlan::new(
        group.params.opening_method(),
        n_a,
        evaluation_trace,
    )?;
    let (derived, products) = cfg_join!(
        || {
            let _span = tracing::info_span!("relation_a_fold_relation").entered();
            group.fold.relation::<O, D>(opening_ctx, &plan)
        },
        || {
            let _span = tracing::info_span!("parallel_cyclic_accumulate_a_rows").entered();
            parallel_accumulate_a_rows::<F, D, true>(
                challenges,
                recomposed_inner_rows,
                n_a,
                consistency_rows,
            )
        }
    );
    let derived = derived?;
    let (a_rows_out, z_consistency) = match derived {
        FoldRelationOutput::EvaluationTrace {
            a_rows,
            z_consistency_high_half,
        } => (a_rows, Some(z_consistency_high_half)),
        FoldRelationOutput::SubringCoefficientPacking { a_rows } => (a_rows, None),
    };

    if a_rows_out.rows().len() != n_a {
        return Err(AkitaError::Internal(
            "A-relation row count differs from the planned row rank".into(),
        ));
    }
    let products = products?;
    let consistency_quotient = match packing_product {
        None => {
            let [consistency_product, ..] = products.as_slice() else {
                return Err(AkitaError::Internal(
                    "evaluation-trace relation accumulation has no consistency product".into(),
                ));
            };
            let mut coefficients = *consistency_product;
            for (destination, &source) in coefficients.iter_mut().zip(
                z_consistency
                    .as_ref()
                    .ok_or_else(|| {
                        AkitaError::Internal(
                            "evaluation-trace fold relation has no consistency high half".into(),
                        )
                    })?
                    .coefficients(),
            ) {
                *destination -= source;
            }
            RelationQuotientOutput::row_from_ring(CyclotomicRing::from_coefficients(coefficients))?
        }
        Some(product) => {
            if z_consistency.is_some() {
                return Err(AkitaError::Internal(
                    "coefficient packing fold relation unexpectedly has a consistency high half"
                        .into(),
                ));
            }
            let geometry = product.geometry();
            RelationQuotientOutput::from_physical_coordinates(
                RelationRowGeometry::new(
                    geometry.challenge_subring_dimension(),
                    geometry.extension_degree(),
                )?,
                product.quotient_high_half_base_field_coordinates().to_vec(),
            )?
        }
    };

    let a_product_offset = usize::from(consistency_rows.is_some());
    let mut a_rows = Vec::with_capacity(n_a);
    match a_rows_out {
        FoldARows::Cyclic(a_cyclic) => {
            // `A · z ≡ Σ c_i · T_i (mod X^D + 1)` => `((Σ c_i · T_i - A · z) mod (X^D - 1)) / 2`
            for (a_idx, a_cyc) in a_cyclic.iter().enumerate() {
                let product_index = a_product_offset.checked_add(a_idx).ok_or_else(|| {
                    AkitaError::Internal("A-relation product index overflow".into())
                })?;
                let mut coefficients = *products.get(product_index).ok_or_else(|| {
                    AkitaError::Internal("A-relation accumulation product is missing".into())
                })?;
                for (destination, &source) in coefficients.iter_mut().zip(a_cyc.coefficients()) {
                    *destination = (*destination - source).half();
                }
                a_rows.push(RelationQuotientOutput::row_from_ring(
                    CyclotomicRing::<F, D>::from_coefficients(coefficients),
                )?);
            }
        }
        FoldARows::Quotients(a_quotients) => {
            let high_half = parallel_accumulate_a_rows::<F, D, false>(
                challenges,
                recomposed_inner_rows,
                n_a,
                None,
            )?;
            for (a_idx, a_quot) in a_quotients.iter().enumerate() {
                let mut coefficients = *high_half.get(a_idx).ok_or_else(|| {
                    AkitaError::Internal("A-relation high-half product is missing".into())
                })?;
                for (destination, &source) in coefficients.iter_mut().zip(a_quot.coefficients()) {
                    *destination -= source;
                }
                a_rows.push(RelationQuotientOutput::row_from_ring(
                    CyclotomicRing::<F, D>::from_coefficients(coefficients),
                )?);
            }
        }
    }
    Ok((consistency_quotient, a_rows))
}

#[allow(clippy::too_many_arguments)]
#[tracing::instrument(skip_all, name = "compute_multi_group_relation_quotient")]
pub(crate) fn compute_multi_group_relation_quotient<F, O, B>(
    opening_ctx: &OperationCtx<'_, F, O>,
    ring_switch_ctx: &OperationCtx<'_, F, B>,
    lp: &CommittedGroupParams,
    opening_batch: &akita_params::OpeningClaimsLayout,
    groups: &[PreparedRingSwitchGroup<F>],
    group_openings: &[RingRelationGroupOpening<F>],
    extension_degree: usize,
    d_quotients: &RingVec<F>,
    y: &RingVec<F>,
    compression: Option<&CompressionWitnessMaterialization<F>>,
) -> Result<RelationQuotientOutput<F>, AkitaError>
where
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize + Ring,
    O: RuntimeRingSwitchProveBackend<F>
        + crate::opaque::RuntimeFoldRelationBackend<F>
        + crate::opaque::FoldHandleBackend<F, AcceptedFold = crate::opaque::CpuAcceptedFold<F>>,
    B: RuntimeRingSwitchProveBackend<F>,
{
    #[cfg(test)]
    MULTI_GROUP_QUOTIENT_CALLS.with(|calls| calls.set(calls.get() + 1));

    lp.validate_opening_batch(opening_batch)?;
    if groups.len() != opening_batch.num_groups()
        || group_openings.len() != opening_batch.num_groups()
    {
        return Err(AkitaError::Internal(
            "relation quotient group counts differ from the validated opening batch".into(),
        ));
    }
    let backend = ring_switch_ctx.backend();
    let prepared = ring_switch_ctx.prepared();
    let relation_geometry =
        akita_params::RelationWitnessGeometry::for_level(lp, opening_batch, extension_degree)?;
    let rhs_layout = relation_geometry.rhs_layout();
    let row_families = rhs_layout.row_families()?;
    let num_rows = row_families.len();
    let n_d_active = lp.open().matrix.output_rank();
    let d_start = row_families
        .iter()
        .position(|row| matches!(row, akita_params::RelationRowFamily::Opening { .. }))
        .ok_or_else(|| {
            AkitaError::Internal("relation quotient row families have no opening tail".into())
        })?;
    let expected_y_len = akita_types::relation_rhs_coeff_len(rhs_layout)?;
    if y.coeff_len() != expected_y_len {
        return Err(AkitaError::InvalidSize {
            expected: expected_y_len,
            actual: y.coeff_len(),
        });
    }
    let ordinary_rhs_len = row_families
        .iter()
        .take_while(|row| {
            !matches!(
                row,
                akita_params::RelationRowFamily::CompressionF { .. }
                    | akita_params::RelationRowFamily::CompressionH { .. }
            )
        })
        .try_fold(0usize, |length, row| {
            length
                .checked_add(row.geometry().physical_coefficient_width())
                .ok_or_else(|| {
                    AkitaError::Internal("ordinary relation RHS coefficient extent overflow".into())
                })
        })?;
    if compression.is_some()
        && y.coeffs()
            .get(..ordinary_rhs_len)
            .ok_or_else(|| {
                AkitaError::Internal(
                    "compressed relation RHS does not cover the ordinary row prefix".into(),
                )
            })?
            .iter()
            .any(|coefficient| !coefficient.is_zero())
    {
        return Err(AkitaError::Internal(
            "compressed relation ordinary RHS prefix is not zero".into(),
        ));
    }
    let mut result: Vec<Option<RelationQuotientRow<F>>> = vec![None; num_rows];
    let order = opening_batch.root_group_order()?;
    if order.len() != rhs_layout.groups.len() {
        return Err(AkitaError::Internal(
            "canonical relation group order count differs from the RHS layout".into(),
        ));
    }

    // Every group owns a native consistency/A/B block. The shared D tail is
    // level-owned and follows all group blocks.
    struct GroupQuotientTask<'a, F: Field + CanonicalEncoding> {
        group_index: usize,
        group: &'a PreparedRingSwitchGroup<F>,
        group_opening: &'a RingRelationGroupOpening<F>,
        group_dims: CommitmentRingDims,
        consistency_row: usize,
        a_range: Range<usize>,
        b_range: Range<usize>,
        b_rhs_range: Range<usize>,
        n_a: usize,
        n_b: usize,
        physical_n_b: usize,
        log_basis_outer: u32,
        log_basis_open: u32,
        planes_per_claim: usize,
        slice_geometry: CommitmentSliceGeometry,
    }

    struct GroupQuotientResult<F: Field> {
        consistency_row: usize,
        consistency_quotient: RelationQuotientRow<F>,
        a_range: Range<usize>,
        a_quotients: Vec<RelationQuotientRow<F>>,
        b_range: Range<usize>,
        b_quotients: Vec<RelationQuotientRow<F>>,
    }

    let mut y_offset = 0usize;
    let mut group_tasks = Vec::with_capacity(order.len());

    for (&group_index, group_rows) in order.iter().zip(&rhs_layout.groups) {
        let group_dims = group_rows.role_dims;
        let group = groups.get(group_index).ok_or_else(|| {
            AkitaError::Internal("canonical relation quotient group is missing".into())
        })?;
        if group.role_dims != group_dims {
            return Err(AkitaError::Internal(
                "prepared relation quotient role dimensions differ from the RHS group".into(),
            ));
        }
        let consistency_row = lp.consistency_row_index(opening_batch, group_index)?;
        y_offset = y_offset
            .checked_add(group_rows.opening_geometry.physical_coefficient_width())
            .ok_or_else(|| {
                AkitaError::Internal("relation quotient consistency RHS offset overflow".into())
            })?;
        let group_opening = group_openings.get(group_index).ok_or_else(|| {
            AkitaError::Internal("canonical relation quotient group opening is missing".into())
        })?;
        let challenges = group_opening.ambient_a_challenges();
        let group_layout = opening_batch.group_layout(group_index)?;
        let log_basis_outer = group.params.log_basis_outer();
        let log_basis_open = group.params.log_basis_open();
        let num_digits_outer = group.params.num_digits_outer();
        let num_digits_open = group.params.num_digits_open();
        let n_a = group.params.a_rows_len();
        let physical_n_b = group.params.b_rows_len();
        let n_b = group.params.logical_b_rows_len()?;
        let num_live_blocks_per_claim = group.params.num_live_blocks();
        let inner_width = group.params.a_col_len();
        validate_i8_setup_log_basis(log_basis_outer, "for multi-group relation quotient")?;
        validate_i8_setup_log_basis(log_basis_open, "for multi-group relation quotient")?;
        if group_layout.num_polynomials() == 0 {
            return Err(AkitaError::Internal(
                "validated relation quotient group has no polynomial".into(),
            ));
        }
        let expected_blocks = group_layout
            .num_polynomials()
            .checked_mul(num_live_blocks_per_claim)
            .ok_or_else(|| {
                AkitaError::Internal("relation quotient group block count overflow".into())
            })?;
        let opening_width = group_rows.opening_geometry.physical_coefficient_width();
        let opening_ratio = opening_width
            .checked_div(group_dims.d_d())
            .filter(|ratio| *ratio != 0 && ratio.is_power_of_two())
            .ok_or_else(|| {
                AkitaError::Internal(
                    "current A-width relation witness cannot carry the opening role".into(),
                )
            })?;
        let expected_e_planes = expected_blocks
            .checked_mul(num_digits_open)
            .and_then(|n| n.checked_mul(opening_ratio))
            .ok_or_else(|| {
                AkitaError::Internal("relation quotient E digit plane count overflow".into())
            })?;
        let expected_e_coeffs = expected_blocks.checked_mul(opening_width).ok_or_else(|| {
            AkitaError::Internal("relation quotient E coefficient extent overflow".into())
        })?;
        let expected_z_coeffs = inner_width.checked_mul(group_dims.d_a()).ok_or_else(|| {
            AkitaError::Internal("relation quotient Z coefficient extent overflow".into())
        })?;
        let expected_recomposed_coeffs = n_a.checked_mul(group_dims.d_a()).ok_or_else(|| {
            AkitaError::Internal(
                "relation quotient recomposed A coefficient extent overflow".into(),
            )
        })?;
        let folded_opening_is_valid = match &group.folded_opening {
            OpeningFamily::EvaluationTrace(e_folded)
                if group_opening.coefficient_packing_geometry().is_none() =>
            {
                e_folded.coeff_len() == expected_e_coeffs
            }
            OpeningFamily::SubringCoefficientPacking(product) => {
                Some(product.geometry()) == group_opening.coefficient_packing_geometry()
                    && product.reduced_base_field_coordinates().len() == opening_width
                    && product.quotient_high_half_base_field_coordinates().len() == opening_width
            }
            _ => false,
        };
        if challenges.len() != expected_blocks {
            return Err(AkitaError::InvalidInput(format!(
                "relation quotient challenge count mismatch: expected {expected_blocks}, actual {}",
                challenges.len(),
            )));
        }
        if !folded_opening_is_valid
            || group.e_hat.total_planes() != expected_e_planes
            || group.e_hat.digit_stride() != group_dims.d_d()
        {
            return Err(AkitaError::Internal(format!(
                "relation quotient group shape mismatch: \
                 folded_opening_is_valid={folded_opening_is_valid} recomposed={} \
                 e_planes={} expected_e_planes={expected_e_planes} \
                 e_stride={} expected_d_d={}",
                group.recomposed_inner_rows.coeff_len() / expected_recomposed_coeffs,
                group.e_hat.total_planes(),
                group.e_hat.digit_stride(),
                group_dims.d_d(),
            )));
        }
        if group.fold.response_coefficient_len() != expected_z_coeffs
            || group.recomposed_inner_rows.coeff_len()
                != expected_blocks
                    .checked_mul(expected_recomposed_coeffs)
                    .ok_or_else(|| {
                        AkitaError::Internal(
                            "relation quotient recomposed group coefficient extent overflow".into(),
                        )
                    })?
        {
            return Err(AkitaError::Internal(
                "relation quotient fold response or recomposed row extent differs from group plan"
                    .into(),
            ));
        }
        let outer_ratio = group_dims
            .d_a()
            .checked_div(group_dims.d_b())
            .filter(|ratio| *ratio != 0 && ratio.is_power_of_two())
            .ok_or_else(|| {
                AkitaError::Internal(
                    "B-role ring dimension must divide the A-role ring dimension".into(),
                )
            })?;
        let expected_t_hat_block_digits = n_a
            .checked_mul(outer_ratio)
            .and_then(|n| n.checked_mul(num_digits_outer))
            .ok_or_else(|| {
                AkitaError::Internal("relation quotient T block digit count overflow".into())
            })?;
        if group.t_hat.block_count() != expected_blocks
            || group.t_hat.digit_stride() != group_dims.d_b()
            || group
                .t_hat
                .block_sizes()
                .iter()
                .any(|&size| size != expected_t_hat_block_digits)
        {
            return Err(AkitaError::Internal(
                "relation quotient T digit blocks differ from the group plan".into(),
            ));
        }
        let slice_geometry = akita_params::CommitmentSliceGeometry::try_new(
            group.params.outer_slice_count(),
            num_live_blocks_per_claim,
            group_layout.num_polynomials(),
            n_a,
            num_digits_outer,
            group_dims.d_a(),
            group_dims.d_b(),
        )?;
        let a_range = lp.a_row_range(opening_batch, group_index)?;
        if a_range.len() != n_a {
            return Err(AkitaError::Internal(
                "relation quotient A range or quotient count differs from the planned row rank"
                    .into(),
            ));
        }
        y_offset = y_offset
            .checked_add(n_a.checked_mul(group_dims.d_a()).ok_or_else(|| {
                AkitaError::Internal("relation quotient A RHS coefficient extent overflow".into())
            })?)
            .ok_or_else(|| {
                AkitaError::Internal("relation quotient A RHS offset overflow".into())
            })?;
        let b_range = lp.commitment_row_range(opening_batch, group_index)?;
        if b_range.len() != n_b {
            return Err(AkitaError::Internal(
                "relation quotient B row range differs from the planned row rank".into(),
            ));
        }
        let b_coeff_len = n_b.checked_mul(group_dims.d_b()).ok_or_else(|| {
            AkitaError::Internal("relation quotient B coefficient extent overflow".into())
        })?;
        let b_start = y_offset;
        let b_end = b_start
            .checked_add(b_coeff_len)
            .ok_or_else(|| AkitaError::Internal("relation quotient B RHS end overflow".into()))?;
        let planes_per_claim = num_live_blocks_per_claim
            .checked_mul(expected_t_hat_block_digits)
            .filter(|count| *count != 0)
            .ok_or_else(|| {
                AkitaError::Internal(
                    "relation quotient B planes per claim overflow or are zero".into(),
                )
            })?;
        y_offset = b_end;
        group_tasks.push(GroupQuotientTask {
            group_index,
            group,
            group_opening,
            group_dims,
            consistency_row,
            a_range,
            b_range,
            b_rhs_range: b_start..b_end,
            n_a,
            n_b,
            physical_n_b,
            log_basis_outer,
            log_basis_open,
            planes_per_claim,
            slice_geometry,
        });
    }

    let execute_group =
        |task: GroupQuotientTask<'_, F>| -> Result<GroupQuotientResult<F>, AkitaError> {
            let (a_res, b_res) = cfg_join!(
                || {
                    akita_params::dispatch_for_field!(
                        ProtocolDispatchSlot::Role(RingRole::Inner),
                        F,
                        task.group_dims.d_a(),
                        |D_A| {
                            compute_group_a_relation_quotients::<F, O, D_A>(
                                opening_ctx,
                                task.group,
                                task.group_opening,
                            )
                        }
                    )
                },
                || {
                    let recomposed_b = if let Some(compression) = compression {
                        RingVec::from_coeffs(
                            compression
                                .source(CompressionSourceId::Outer {
                                    group_index: task.group_index,
                                })?
                                .witness()
                                .stages()
                                .first()
                                .ok_or_else(|| {
                                    AkitaError::Internal(
                                        "outer compression witness has no first packed stage"
                                            .into(),
                                    )
                                })?
                                .recompose::<F>()?,
                        )
                    } else {
                        RingVec::from_coeffs(
                            y.coeffs()
                                .get(task.b_rhs_range.clone())
                                .ok_or_else(|| {
                                    AkitaError::Internal(
                                        "relation quotient B RHS coordinate range is out of bounds"
                                            .into(),
                                    )
                                })?
                                .to_vec(),
                        )
                    };
                    akita_params::dispatch_for_field!(
                        ProtocolDispatchSlot::Role(RingRole::Outer),
                        F,
                        task.group_dims.d_b(),
                        |D_B| {
                            let t_hat_planes = task.group.t_hat.typed_planes::<D_B>()?;
                            let eval_slice = |slice_input: &[[i8; D_B]]| {
                                let b_rows = RingSwitchRelationKernel::relation_rows(
                                    backend,
                                    prepared,
                                    RingSwitchRelationView {
                                        e_hat: &[],
                                        t_hat: slice_input,
                                    },
                                    RingSwitchRelationPlan {
                                        n_d: 0,
                                        n_b: task.physical_n_b,
                                        n_a: 0,
                                        log_basis_open: task.log_basis_open,
                                        log_basis_outer: task.log_basis_outer,
                                    },
                                )?;
                                if b_rows.b_cyclic.len() != task.physical_n_b
                                    || !b_rows.d_negacyclic.is_empty()
                                    || !b_rows.d_cyclic.is_empty()
                                    || !b_rows.a_quotients.is_empty()
                                {
                                    return Err(AkitaError::Internal(
                                    "B-relation kernel output shape differs from the slice plan"
                                        .into(),
                                ));
                                }
                                Ok(b_rows.b_cyclic)
                            };
                            let b_cyclic = if task.slice_geometry.slice_count().get() <= 1 {
                                let mut rows = Vec::with_capacity(task.n_b);
                                for_each_outer_slice_input::<D_B>(
                                    t_hat_planes.chunks(task.planes_per_claim),
                                    &task.slice_geometry,
                                    |slice_input| {
                                        rows.extend(eval_slice(slice_input)?);
                                        Ok(())
                                    },
                                )?;
                                rows
                            } else {
                                let _span =
                                    tracing::info_span!("relation_b_multi_slice_cyclic").entered();
                                // SAFETY: `typed_planes` borrows the complete digit slice;
                                // the optional extent comes from the same owning PageAlignedBuffer.
                                unsafe {
                                    RingSwitchRelationKernel::relation_b_multi_slice_cyclic_rows(
                                        backend,
                                        prepared,
                                        t_hat_planes,
                                        task.group.t_hat.digits_page_aligned_bytes(),
                                        &MultiSliceBPlan {
                                            physical_n_b: task.physical_n_b,
                                            planes_per_claim: task.planes_per_claim,
                                            geometry: &task.slice_geometry,
                                            log_basis_outer: task.log_basis_outer,
                                        },
                                    )
                                }?
                            };
                            if b_cyclic.len() != task.n_b {
                                return Err(AkitaError::Internal(
                                    "B-relation cyclic row count differs from the planned row rank"
                                        .into(),
                                ));
                            }
                            let mut b_quotients = Vec::with_capacity(task.n_b);
                            for commit_idx in 0..task.n_b {
                                let reduced =
                                    ring_from_flat_y::<F, D_B>(&recomposed_b, commit_idx * D_B)?;
                                b_quotients.push(RelationQuotientOutput::row_from_ring(
                                    quotient_from_cyclic_and_reduced(
                                        b_cyclic.get(commit_idx).ok_or_else(|| {
                                            AkitaError::Internal(
                                            "B-relation cyclic row for the commitment is missing"
                                                .into(),
                                        )
                                        })?,
                                        &reduced,
                                    ),
                                )?);
                            }
                            Ok::<Vec<RelationQuotientRow<F>>, AkitaError>(b_quotients)
                        }
                    )
                }
            );
            let (consistency_quotient, a_quotients) = a_res?;
            if a_quotients.len() != task.n_a {
                return Err(AkitaError::Internal(
                    "relation quotient A range or quotient count differs from the planned row rank"
                        .into(),
                ));
            }
            let b_quotients = b_res?;
            Ok(GroupQuotientResult {
                consistency_row: task.consistency_row,
                consistency_quotient,
                a_range: task.a_range,
                a_quotients,
                b_range: task.b_range,
                b_quotients,
            })
        };

    let group_results = if group_tasks.len() <= 1 {
        group_tasks
            .into_iter()
            .map(execute_group)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        cfg_into_iter!(group_tasks)
            .map(execute_group)
            .collect::<Result<Vec<_>, _>>()?
    };

    for group_result in group_results {
        if result
            .get(group_result.consistency_row)
            .ok_or_else(|| {
                AkitaError::Internal("relation quotient consistency output slot is missing".into())
            })?
            .is_some()
        {
            return Err(AkitaError::Internal(
                "relation quotient consistency output slot is already populated".into(),
            ));
        }
        result[group_result.consistency_row] = Some(group_result.consistency_quotient);
        for (row_idx, quotient) in group_result.a_range.zip(group_result.a_quotients) {
            result[row_idx] = Some(quotient);
        }
        for (row_idx, quotient) in group_result.b_range.zip(group_result.b_quotients) {
            result[row_idx] = Some(quotient);
        }
    }

    if n_d_active != 0 {
        let d_coeff_len = n_d_active
            .checked_mul(rhs_layout.d_ring_dimension)
            .ok_or_else(|| {
                AkitaError::Internal("relation quotient D coefficient extent overflow".into())
            })?;
        let d_end = y_offset
            .checked_add(d_coeff_len)
            .ok_or_else(|| AkitaError::Internal("relation quotient D RHS end overflow".into()))?;
        akita_params::dispatch_for_field!(
            ProtocolDispatchSlot::Role(RingRole::Opening),
            F,
            rhs_layout.d_ring_dimension,
            |D_D| {
                let d_rows = d_quotients.as_ring_slice::<D_D>().map_err(|_| {
                    AkitaError::Internal("relation D quotient ring storage is invalid".into())
                })?;
                if d_rows.len() != n_d_active {
                    return Err(AkitaError::Internal(
                        "relation quotient D row count differs from the opening rank".into(),
                    ));
                }
                for (d_idx, quotient) in d_rows.iter().enumerate() {
                    let row_idx = d_start.checked_add(d_idx).ok_or_else(|| {
                        AkitaError::Internal("relation quotient D output row index overflow".into())
                    })?;
                    result[row_idx] = Some(RelationQuotientOutput::row_from_ring(*quotient)?);
                }
                Ok::<(), AkitaError>(())
            }
        )?;
        y_offset = d_end;
    }
    for (row_index, family) in row_families.iter().enumerate() {
        let (source, map_index, geometry) = match *family {
            akita_params::RelationRowFamily::CompressionF {
                group_index,
                map_index,
                geometry,
            } => (
                CompressionSourceId::Outer { group_index },
                map_index,
                geometry,
            ),
            akita_params::RelationRowFamily::CompressionH {
                map_index,
                geometry,
            } => (CompressionSourceId::Opening, map_index, geometry),
            _ => continue,
        };
        if geometry.coordinate_plane_count() != 1 {
            return Err(AkitaError::Internal(
                "compression quotient requires one native coordinate plane".into(),
            ));
        }
        let ring_dim = geometry.polynomial_modulus_dimension();
        let compression = compression.ok_or_else(|| {
            AkitaError::Internal("compression relation quotient material is missing".into())
        })?;
        let quotient = compression.source(source)?.quotient(map_index)?;
        if quotient.ring_dim() != ring_dim || quotient.coeff_len() != ring_dim {
            return Err(AkitaError::Internal(format!(
                "compression quotient width mismatch: expected {ring_dim}, actual {}",
                quotient.coeff_len(),
            )));
        }
        result[row_index] = Some(RelationQuotientRow::new(
            geometry,
            quotient.coeffs().to_vec(),
        )?);
        let rhs_end = y_offset
            .checked_add(ring_dim)
            .ok_or_else(|| AkitaError::Internal("compression relation RHS end overflow".into()))?;
        let rhs_row = y.coeffs().get(y_offset..rhs_end).ok_or_else(|| {
            AkitaError::Internal("compression relation RHS row range is out of bounds".into())
        })?;
        let source_witness = compression.source(source)?;
        if map_index + 1 == akita_params::COMPRESSION_MAP_COUNT {
            if rhs_row != source_witness.terminal.coefficients() {
                return Err(AkitaError::Internal(
                    "terminal compression relation RHS differs from its witness".into(),
                ));
            }
        } else if rhs_row.iter().any(|coefficient| !coefficient.is_zero()) {
            return Err(AkitaError::Internal(
                "nonterminal compression relation RHS row is not zero".into(),
            ));
        }
        y_offset = rhs_end;
    }
    if y_offset != y.coeff_len() {
        return Err(AkitaError::Internal(
            "relation quotient RHS traversal did not consume all coefficients".into(),
        ));
    }
    RelationQuotientOutput::from_slots(result)
}

#[cfg(test)]
#[path = "relation_quotient/tests.rs"]
mod tests;
