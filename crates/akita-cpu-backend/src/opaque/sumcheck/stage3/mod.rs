//! Shared setup-product sumcheck for ordinary and accumulated contributions.
//!
//! The table is laid out as `left * right_len + right`. The right factor is
//! bound first, then the left factor. This matches setup products of the form
//! `S(i, y) * setup_index_weight(i) * alpha(y)` without materializing the full
//! `setup_index_weight(i) * alpha(y)` table.

pub(in crate::opaque::sumcheck) mod device;
pub(super) mod product_table;
#[cfg(test)]
mod session_tests;
pub(super) mod utils;

pub use device::{
    Stage3ContractCoeffsInput, Stage3ContractIndicesInput, Stage3SetupDevice, STAGE3_SETUP_DEVICE,
};

use crate::arithmetic::PinnedSetupMatrix;
use crate::opaque::OperationBinding;
use crate::opaque::{CpuBackend, OpaqueStage3Kernel, Stage3Request};
use akita_algebra::eq_poly::EqPolynomial;
use akita_algebra::ring::{scalar_powers, scalar_powers_with_stride};
use jolt_poly::UnivariatePoly;

use akita_error::AkitaError;
use akita_params::{CommittedGroupParams, RelationAddressGeometry};
use akita_serialization::AkitaSerialize;
use akita_sumcheck::SumcheckKernel;
use akita_types::{
    ensure_setup_envelope, setup_prefix_coverage_eval_len, shared_setup_fold_gadget, FpExtEncoding,
    PreparedRelationAddress, RingRelationInstance, SetupContributionGroupInputs,
    SetupContributionPlan,
};
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, ExtField, Field, MulBaseUnreduced, Ring};
use product_table::{SetupProductSource, SetupProductSumcheck};
use std::sync::Arc;

/// Linear setup-product state. Its setup allocation survives cache trimming.
pub struct CpuStage3Session<F: Field, E: Field> {
    binding: OperationBinding,
    lease: crate::opaque::ScopeLease,
    setup: Stage3Setup<F, E>,
}

enum Stage3Setup<F: Field, E: Field> {
    Bound(SetupProductSumcheck<F, E>),
    Prepared(Vec<super::setup_batch::CpuPreparedSetupQuery<E>>),
}

mod accumulation;

impl<F, E> OpaqueStage3Kernel<F, E> for CpuBackend<F, E>
where
    F: Field + CanonicalEncoding + AkitaSerialize + 'static,
    E: Field
        + Ring
        + MulBaseUnreduced<F>
        + FpExtEncoding<F>
        + ExtField<F>
        + AkitaSerialize
        + 'static,
{
    type Stage3SessionHandle = CpuStage3Session<F, E>;

    fn prepare_setup_batch(
        &self,
        request: akita_prover::backend::SetupBatchRequest<'_, F, E, Self::ProofSessionHandle>,
    ) -> Result<
        (
            akita_types::setup_claims::SetupBatchStatement<E>,
            Self::Stage3SessionHandle,
        ),
        AkitaError,
    > {
        accumulation::prepare(self, request)
    }

    fn bind_setup_batch(
        &self,
        session: &mut Self::Stage3SessionHandle,
        statement: &akita_types::setup_claims::SetupBatchStatement<E>,
        coefficients: &[E],
    ) -> Result<E, AkitaError> {
        use akita_prover::backend::SetupBatchBackend;
        self.validate_leased_binding(&session.binding, &session.lease)?;
        let Stage3Setup::Prepared(prepared) = &mut session.setup else {
            return Err(AkitaError::InvalidInput(
                "setup batch was already bound".into(),
            ));
        };
        let claim = statement.input_claim(coefficients)?;
        let kernel = self.begin_setup_batch(statement, std::mem::take(prepared), coefficients)?;
        session.setup = Stage3Setup::Bound(kernel);
        Ok(claim)
    }

    fn begin_stage3(
        &self,
        request: Stage3Request<'_, F, E, Self::ProofSessionHandle>,
    ) -> Result<(E, Self::Stage3SessionHandle), AkitaError> {
        let proof = request.session.validate_owner(self.owner())?;
        let scope = proof.scope_id();
        let context = crate::opaque::ProofContext::new(
            self.owner_id(),
            self.owner().setup_digest(),
            scope,
            request.level,
        );
        let binding = self.binding(request.session, &context)?;
        let lease = binding.scope_lease().clone();
        let (schedule, _) = proof.proof_plan()?;
        let parameters = if request.level == 0 {
            &schedule.root.params
        } else {
            &schedule
                .recursive_folds
                .get(request.level as usize - 1)
                .ok_or_else(|| {
                    AkitaError::InvalidInput(
                        "stage 3 level is outside the admitted schedule".into(),
                    )
                })?
                .params
        };
        let next = &schedule
            .recursive_folds
            .get(request.level as usize)
            .ok_or_else(|| {
                AkitaError::InvalidInput("stage 3 has no next fold at the requested level".into())
            })?
            .params;
        if parameters != request.parameters || next != request.next_parameters {
            return Err(AkitaError::InvalidInput(
                "Stage 3 parameters differ from the admitted proof".into(),
            ));
        }
        // Scope the Metal setup pin to this Stage-3 session so 256 MiB is not held
        // pinned across Stages 0..7 of subsequent warm proofs.
        let pinned_setup = Arc::new(PinnedSetupMatrix::new(Arc::clone(
            &self.prepared()?.expanded,
        )));
        let setup_coefficient_bits = request
            .address_geometry
            .relation_coefficient_variable_count();
        let setup_x_challenges = request
            .stage2_challenges
            .get(setup_coefficient_bits..)
            .ok_or_else(|| {
                AkitaError::InvalidInput(
                    "stage 3 challenge vector is shorter than the relation coefficient prefix"
                        .into(),
                )
            })?;
        let setup = build_setup_product_term(
            pinned_setup,
            request.prefix,
            request.parameters,
            request.next_parameters,
            request.relation,
            request.tau1,
            request.alpha,
            setup_x_challenges,
            request.address_geometry,
        )?;
        let claim = setup.input_claim();
        Ok((
            claim,
            CpuStage3Session {
                binding,
                lease,
                setup: Stage3Setup::Bound(setup),
            },
        ))
    }

    fn stage3_round_polynomial(
        &self,
        session: &mut Self::Stage3SessionHandle,
        round: usize,
        claim: E,
    ) -> Result<UnivariatePoly<E>, AkitaError> {
        self.validate_leased_binding(&session.binding, &session.lease)?;
        #[allow(irrefutable_let_patterns)]
        let Stage3Setup::Bound(setup) = &mut session.setup
        else {
            return Err(AkitaError::InvalidInput("unbound setup batch".into()));
        };
        setup.round_polynomial(round, claim)
    }

    fn bind_stage3_challenge(
        &self,
        session: &mut Self::Stage3SessionHandle,
        round: usize,
        challenge: E,
    ) -> Result<(), AkitaError> {
        self.validate_leased_binding(&session.binding, &session.lease)?;
        #[allow(irrefutable_let_patterns)]
        let Stage3Setup::Bound(setup) = &mut session.setup
        else {
            return Err(AkitaError::InvalidInput("unbound setup batch".into()));
        };
        setup.bind_challenge(round, challenge)
    }

    fn finish_stage3(&self, session: Self::Stage3SessionHandle) -> Result<E, AkitaError> {
        self.validate_leased_binding(&session.binding, &session.lease)?;
        #[allow(irrefutable_let_patterns)]
        let Stage3Setup::Bound(setup) = session.setup
        else {
            return Err(AkitaError::InvalidInput("unbound setup batch".into()));
        };
        setup.folded_table_value()
    }
}

#[allow(clippy::too_many_arguments)]
fn build_setup_product_term<F, E>(
    pinned_setup: Arc<PinnedSetupMatrix<F>>,
    prefix: &akita_params::SetupPrefixSlotId,
    lp: &CommittedGroupParams,
    next_fold_level_params: &CommittedGroupParams,
    relation: &RingRelationInstance<F>,
    tau1: &[E],
    alpha: E,
    x_challenges: &[E],
    relation_address_geometry: RelationAddressGeometry,
) -> Result<SetupProductSumcheck<F, E>, AkitaError>
where
    F: Field + CanonicalEncoding + AkitaSerialize + 'static,
    E: FpExtEncoding<F> + Ring + ExtField<F> + MulBaseUnreduced<F> + AkitaSerialize + 'static,
{
    let (geometry, setup_index_weight, alpha_pows) = {
        let _span = tracing::info_span!("stage3_setup_weights_prepare").entered();
        let plan = prepare_setup_contribution_plan::<F, E>(
            relation,
            lp,
            tau1,
            x_challenges,
            relation_address_geometry,
        )?;
        let geometry = plan.projection_geometry();
        let setup_idx_len = geometry
            .required()
            .checked_next_power_of_two()
            .ok_or_else(|| {
                AkitaError::InvalidSetup("setup product index length overflow".into())
            })?;
        let (alpha_pows, setup_index_weight) =
            cfg_join!(|| scalar_powers(alpha, geometry.alpha_power_len()), || {
                materialize_setup_index_weights_fast(&plan, alpha, setup_idx_len)
            });
        (geometry, setup_index_weight?, alpha_pows)
    };

    let active_weight_rows = geometry.required();
    let ring_d = geometry.base_ring_dim();
    let _source_span = tracing::info_span!(
        "stage3_setup_source_select",
        active_weight_rows,
        ring_dim = ring_d,
    )
    .entered();
    let expanded = pinned_setup.expanded.as_ref();
    ensure_setup_envelope(expanded, active_weight_rows, ring_d)?;
    let natural_field_len = geometry.natural_field_len();
    let selected_slot_id = next_fold_level_params.setup_prefix().ok_or_else(|| {
        AkitaError::InvalidSetup("Stage 3 requires a selected setup-prefix slot".to_string())
    })?;
    if selected_slot_id.slot_id().as_ref() != Some(prefix) {
        return Err(AkitaError::InvalidSetup(
            "Stage 3 setup prefix mismatch".into(),
        ));
    }
    let setup_eval_len = setup_prefix_coverage_eval_len(
        Some(expanded.shared_matrix().num_field_elements()),
        prefix,
        next_fold_level_params,
        natural_field_len,
        ring_d,
        "selected setup-prefix slot does not cover setup product",
    )?;
    // Ring elements at `ring_d` are `ring_d` consecutive field coefficients of
    // the flat shared matrix; read them directly instead of building a typed
    // ring view that would immediately be flattened back into the table. The
    // setup weight is zero after `active_weight_rows`, but the committed and
    // opened setup source is the actual full power-of-two prefix.
    let setup_field = expanded.shared_matrix().as_field_slice();
    let setup_idx_len = setup_index_weight.len();
    if setup_idx_len > setup_eval_len {
        return Err(AkitaError::InvalidSetup(
            "setup product exceeds selected setup view".to_string(),
        ));
    }

    let source_len = setup_idx_len
        .checked_mul(ring_d)
        .ok_or_else(|| AkitaError::InvalidSetup("setup product source length overflow".into()))?;
    setup_field.get(..source_len).ok_or_else(|| {
        AkitaError::InvalidSetup("setup source is shorter than product view".into())
    })?;
    drop(_source_span);

    SetupProductSumcheck::new(
        SetupProductSource::Expanded(pinned_setup),
        active_weight_rows,
        setup_index_weight,
        alpha_pows.to_vec(),
    )
}

struct RoleStride<E: Field> {
    ratio: usize,
    shift: u32,
    mask: usize,
    scale: Option<Vec<E>>,
}

impl<E: Field> RoleStride<E> {
    fn new(
        ratio: usize,
        role_dim: usize,
        base_ring_dim: usize,
        alpha: E,
    ) -> Result<Self, AkitaError> {
        if !ratio.is_power_of_two() {
            return Err(AkitaError::InvalidSetup(
                "setup projection ratio must be a power of two".into(),
            ));
        }
        let dim_ratio = role_dim
            .checked_div(base_ring_dim)
            .filter(|count| *count != 0 && role_dim.is_multiple_of(base_ring_dim))
            .ok_or_else(|| {
                AkitaError::InvalidSetup(
                    "setup role dimension does not decompose over its base ring".into(),
                )
            })?;
        let scale = if dim_ratio == 1 {
            None
        } else {
            Some(scalar_powers_with_stride(alpha, base_ring_dim, dim_ratio)?)
        };
        Ok(Self {
            ratio,
            shift: ratio.trailing_zeros(),
            mask: ratio - 1,
            scale,
        })
    }

    #[inline(always)]
    fn add_chunk(
        &self,
        chunk: &mut [E],
        chunk_start: usize,
        footprint: usize,
        mut term_at: impl FnMut(usize) -> Option<E>,
    ) {
        let limit = footprint
            .saturating_mul(self.ratio)
            .min(chunk_start + chunk.len());
        if chunk_start >= limit {
            return;
        }
        let sub = &mut chunk[..limit - chunk_start];
        let mut idx = chunk_start >> self.shift;
        let mut lane = chunk_start & self.mask;
        let scale = self.scale.as_deref();
        let mut cur = term_at(idx);
        for slot in sub {
            if let Some(term) = cur {
                *slot += match scale {
                    Some(sc) => sc[lane] * term,
                    None => term,
                };
            }
            lane += 1;
            if lane == self.ratio {
                lane = 0;
                idx += 1;
                cur = (idx < footprint).then(|| term_at(idx)).flatten();
            }
        }
    }
}

struct PreparedGroupWeights<'a, E: Field> {
    d: RoleStride<E>,
    d_col_start: usize,
    d_col_end: usize,
    e_eq: Vec<E>,
    b: RoleStride<E>,
    b_footprint: usize,
    physical_b_weights: Vec<E>,
    a: RoleStride<E>,
    a_footprint: usize,
    z_cols: usize,
    a_row_weights: &'a [E],
    z_eq: Vec<E>,
}

/// Fast parallel materialization of `plan.materialize_setup_index_weights(alpha)`
/// padded directly to `padded_len >= plan.required()`.
pub(crate) fn materialize_setup_index_weights_fast<E: Field>(
    plan: &SetupContributionPlan<E>,
    alpha: E,
    padded_len: usize,
) -> Result<Vec<E>, AkitaError> {
    let required = plan.required();
    if padded_len < required {
        return Err(AkitaError::InvalidSize {
            expected: required,
            actual: padded_len,
        });
    }
    let base_ring_dim = plan.projection_geometry().base_ring_dim();
    let d_rows = plan.d_rows();
    let d_physical_cols = plan.d_physical_cols();
    let d_weights = plan.d_weights();
    let d_footprint = d_rows
        .checked_mul(d_physical_cols)
        .ok_or_else(|| AkitaError::InvalidSetup("setup D footprint overflow".into()))?;
    if d_rows > d_weights.len() {
        return Err(AkitaError::InvalidSetup(
            "setup D row count exceeds weight table".into(),
        ));
    }

    let groups = plan.groups();
    let prepared_groups: Vec<PreparedGroupWeights<'_, E>> = cfg_iter!(groups)
        .map(|group| -> Result<PreparedGroupWeights<'_, E>, AkitaError> {
            let dims = group.role_dims();
            let a = RoleStride::new(group.a_ratio(), dims.d_a(), base_ring_dim, alpha)?;
            let b = RoleStride::new(group.b_ratio(), dims.d_b(), base_ring_dim, alpha)?;
            let d = RoleStride::new(group.d_ratio(), dims.d_d(), base_ring_dim, alpha)?;
            let d_col_range = group.d_col_range();
            let (z_eq_res, (b_res, e_eq_res)) = cfg_join!(
                || plan.materialize_role_tensor_weights(
                    group.a_relation_ratio(),
                    group.a_tensors(),
                    group.z_cols(),
                    alpha,
                ),
                || cfg_join!(
                    || {
                        let t_eq = plan.materialize_role_tensor_weights(
                            group.b_relation_ratio(),
                            group.physical_b().relation_tensors(),
                            group.physical_b().logical_input_width(),
                            alpha,
                        )?;
                        group.physical_b().contract_logical_column_weights(&t_eq)
                    },
                    || plan.materialize_role_tensor_weights(
                        group.d_relation_ratio(),
                        group.d_tensors(),
                        d_col_range.len(),
                        alpha,
                    )
                )
            );
            let (z_eq, physical_b_weights, e_eq) = (z_eq_res?, b_res?, e_eq_res?);
            let b_footprint = group.physical_b().physical_footprint()?;
            if b_footprint > physical_b_weights.len() {
                return Err(AkitaError::Internal(
                    "setup B index exceeds the physical B weight table".into(),
                ));
            }
            let z_cols = group.z_cols();
            let n_a = group.n_a();
            let a_footprint = n_a
                .checked_mul(z_cols)
                .ok_or_else(|| AkitaError::InvalidSetup("setup A footprint overflow".into()))?;
            let a_row_weights = group.a_row_weights();
            if n_a > a_row_weights.len() || z_cols > z_eq.len() {
                return Err(AkitaError::Internal(
                    "setup A index exceeds its row or column weight table".into(),
                ));
            }
            if d_col_range.len() > e_eq.len() {
                return Err(AkitaError::Internal(
                    "setup D column exceeds the E column weight table".into(),
                ));
            }
            Ok(PreparedGroupWeights {
                d,
                d_col_start: d_col_range.start,
                d_col_end: d_col_range.end,
                e_eq,
                b,
                b_footprint,
                physical_b_weights,
                a,
                a_footprint,
                z_cols,
                a_row_weights,
                z_eq,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut out = vec![E::zero(); padded_len];
    if required == 0 || prepared_groups.is_empty() {
        return Ok(out);
    }

    const CHUNK_LEN: usize = 4096;
    let fill_chunk = |chunk_start: usize, chunk: &mut [E]| {
        for gw in &prepared_groups {
            if d_footprint > 0 && d_physical_cols > 0 && gw.d_col_start < gw.d_col_end {
                let mut d_row = (chunk_start >> gw.d.shift) / d_physical_cols;
                let mut d_col = (chunk_start >> gw.d.shift) % d_physical_cols;
                let mut first = true;
                gw.d.add_chunk(chunk, chunk_start, d_footprint, |_| {
                    if !first {
                        d_col += 1;
                        if d_col == d_physical_cols {
                            d_col = 0;
                            d_row += 1;
                        }
                    }
                    first = false;
                    (d_col >= gw.d_col_start && d_col < gw.d_col_end)
                        .then(|| d_weights[d_row] * gw.e_eq[d_col - gw.d_col_start])
                });
            }
            if gw.b_footprint > 0 {
                gw.b.add_chunk(chunk, chunk_start, gw.b_footprint, |idx| {
                    Some(gw.physical_b_weights[idx])
                });
            }
            if gw.a_footprint > 0 && gw.z_cols > 0 {
                let mut a_row = (chunk_start >> gw.a.shift) / gw.z_cols;
                let mut a_col = (chunk_start >> gw.a.shift) % gw.z_cols;
                let mut first = true;
                gw.a.add_chunk(chunk, chunk_start, gw.a_footprint, |_| {
                    if !first {
                        a_col += 1;
                        if a_col == gw.z_cols {
                            a_col = 0;
                            a_row += 1;
                        }
                    }
                    first = false;
                    Some(gw.a_row_weights[a_row] * gw.z_eq[a_col])
                });
            }
        }
    };

    let active = &mut out[..required];
    if required >= CHUNK_LEN * 2 {
        cfg_chunks_mut!(active, CHUNK_LEN)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| fill_chunk(chunk_idx * CHUNK_LEN, chunk));
    } else {
        fill_chunk(0, active);
    }

    Ok(out)
}

/// Build the stage-3 setup-contribution plan from local prover inputs.
fn prepare_setup_contribution_plan<F, E>(
    relation: &RingRelationInstance<F>,
    lp: &CommittedGroupParams,
    tau1: &[E],
    x_challenges: &[E],
    relation_address_geometry: RelationAddressGeometry,
) -> Result<SetupContributionPlan<E>, AkitaError>
where
    F: Field + CanonicalEncoding + akita_serialization::AkitaSerialize,
    E: Field + ExtField<F>,
{
    let opening_batch = relation.opening_batch();
    let chunk_layout = relation.segment_layout(lp, None)?;
    let rows = lp.relation_matrix_row_count(opening_batch.num_groups())?;
    let eq_tau1: Arc<[E]> = EqPolynomial::evals_prefix(tau1, rows)?.into();

    lp.validate_opening_batch(opening_batch)?;
    let order = opening_batch.root_group_order()?;
    if order.iter().any(|&group_index| {
        chunk_layout.num_chunks_for_group(group_index) != lp.witness_chunk.num_chunks
    }) {
        return Err(AkitaError::Internal(
            "multi-group witness layout does not match root group order".to_string(),
        ));
    }

    let mut groups = Vec::with_capacity(order.len());
    for &group_index in &order {
        let group_lp = lp.group_params(opening_batch, group_index)?;
        let group_layout = opening_batch.group_layout(group_index)?;
        let num_claims = group_layout.num_polynomials();
        let n_a = group_lp.a_rows_len();
        let n_b = group_lp.logical_b_rows_len()?;
        let a_range = lp.a_row_range(opening_batch, group_index)?;
        let b_range = lp.commitment_row_range(opening_batch, group_index)?;
        if a_range.len() != n_a || b_range.len() != n_b {
            return Err(AkitaError::Internal(
                "multi-group row ranges do not match group matrix heights".to_string(),
            ));
        }
        groups.push(SetupContributionGroupInputs {
            group_id: group_index,
            num_claims,
            depth_fold: group_lp.num_digits_fold(),
            a_row_start: a_range.start,
            b_row_start: b_range.start,
        });
    }

    let fold_gadget = shared_setup_fold_gadget::<F>(lp, opening_batch, &groups);
    let plan = SetupContributionPlan::prepare::<F>(
        lp,
        opening_batch,
        relation.extension_degree(),
        eq_tau1,
        &chunk_layout,
        &groups,
        PreparedRelationAddress::new(x_challenges)?,
        fold_gadget.as_deref(),
        relation_address_geometry,
    )?;
    Ok(plan)
}
