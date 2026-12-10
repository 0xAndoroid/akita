use super::{CpuBackend, CpuPreparedSetup};
use crate::arithmetic::requirements::NttOperationCluster;
use crate::kernels::linear::{
    centered_cyclic_rows, centered_quotient_rows_with_i16_tail, centered_rows_abs_bound,
    digit_relation_matrix_extent, digit_relation_rows_cached_prover_bounds,
    digit_relation_rows_streamed_prover_bounds, fused_quotient_matrix_extent,
    fused_split_eq_quotients_prover_bounds, fused_split_eq_quotients_prover_bounds_cyclic_only,
    fused_split_eq_quotients_streamed_prover_bounds, try_multi_slice_i8_cyclic_rows_device,
    DigitRelationRows, FusedQuotientRows, MultiSliceBPlan,
};
use crate::opaque::plans::RingSwitchRelationRows;
use crate::opaque::RingSwitchRelationKernel;
use crate::opaque::RingSwitchRelationPlan;
use crate::opaque::RingSwitchRelationView;
use akita_algebra::CyclotomicRing;
use akita_error::AkitaError;
use akita_types::{centered_quotient_requires_i16_tail_for_field, NttCacheKey, NttTransformDomain};
use jolt_field::{CanonicalEncoding, Field};

fn validate_role_shape(role: &str, rows: usize, width: usize) -> Result<(), AkitaError> {
    if rows != 0 && width == 0 {
        return Err(AkitaError::InvalidInput(format!(
            "active ring-switch {role} role must have a nonzero source width"
        )));
    }
    Ok(())
}

fn cached_b_a_rows<F: Field + CanonicalEncoding, const D: usize>(
    prepared: &CpuPreparedSetup<F>,
    t_hat: &[[i8; D]],
    z: &[[i32; D]],
    z_inf_norm: u32,
    plan: RingSwitchRelationPlan,
) -> Result<FusedQuotientRows<F, D>, AkitaError> {
    let mut cyclic_requirement: Option<NttCacheKey> = None;
    for (rows, width) in [(plan.n_b, t_hat.len()), (plan.n_a, z.len())] {
        if rows == 0 {
            continue;
        }
        let role_requirement =
            NttCacheKey::from_matrix_shape(D, rows, width, NttTransformDomain::Cyclic)?;
        cyclic_requirement = Some(match cyclic_requirement {
            Some(current) => current.join(role_requirement)?,
            None => role_requirement,
        });
    }
    let cyclic_requirement = cyclic_requirement
        .ok_or_else(|| AkitaError::InvalidSetup("ring-switch relation has no B/A rows".into()))?;
    prepared.with_shared_cyclic_ntt::<D, _>(cyclic_requirement, |cyclic_ntt| {
        if plan.n_a == 0 {
            return fused_split_eq_quotients_prover_bounds_cyclic_only(
                cyclic_ntt,
                plan.n_b,
                t_hat,
                plan.log_basis_outer,
            );
        }
        let negacyclic_requirement =
            NttCacheKey::from_matrix_shape(D, plan.n_a, z.len(), NttTransformDomain::Negacyclic)?;
        prepared.with_shared_ntt::<D, _>(negacyclic_requirement, |negacyclic_ntt| {
            if centered_quotient_requires_i16_tail_for_field::<F, D>(
                centered_rows_abs_bound(z, z.len()).max(u64::from(z_inf_norm)),
            )? {
                let tail_requirement = NttCacheKey::from_matrix_shape(
                    D,
                    plan.n_a,
                    z.len(),
                    NttTransformDomain::I16TailBothTransforms,
                )?;
                return prepared.with_shared_ntt::<D, _>(tail_requirement, |tail_ntt| {
                    let b_rows = fused_split_eq_quotients_prover_bounds(
                        negacyclic_ntt,
                        cyclic_ntt,
                        plan.n_b,
                        0,
                        t_hat,
                        &[],
                        0,
                        plan.log_basis_outer,
                    )?;
                    let a_quotients = centered_quotient_rows_with_i16_tail(
                        negacyclic_ntt,
                        cyclic_ntt,
                        tail_ntt,
                        plan.n_a,
                        z,
                        z_inf_norm,
                    )?;
                    Ok(FusedQuotientRows {
                        b_cyclic: b_rows.b_cyclic,
                        a_quotients,
                    })
                });
            }
            let rows = fused_split_eq_quotients_prover_bounds(
                negacyclic_ntt,
                cyclic_ntt,
                plan.n_b,
                plan.n_a,
                t_hat,
                z,
                z_inf_norm,
                plan.log_basis_outer,
            )?;
            Ok(rows)
        })
    })
}

/// Returns `(rows, is_cyclic)`. Uses the cyclic-only device path when accepted;
/// falls back to CPU `relation_b_a_rows` returning quotients directly.
///
/// # Safety
/// If `z_backing_bytes` is supplied, `z` must start at the beginning of that
/// page-aligned backing allocation and have that many initialized, immutable bytes
/// for the duration of the call.
pub(crate) unsafe fn relation_a_rows_or_cyclic<F: Field + CanonicalEncoding, E, const D: usize>(
    backend: &CpuBackend<F, E>,
    prepared: &CpuPreparedSetup<F>,
    z: &[[i32; D]],
    z_backing_bytes: Option<usize>,
    z_inf_norm: u32,
    n_a: usize,
) -> Result<(Vec<CyclotomicRing<F, D>>, bool), AkitaError> {
    let extent = fused_quotient_matrix_extent(0, 0, n_a, z.len())?;
    if extent == 0 {
        return Ok((vec![CyclotomicRing::<F, D>::zero(); n_a], true));
    }
    if backend.ntt_operation_uses_cache(NttOperationCluster::RingSwitch, extent)
        && !centered_quotient_requires_i16_tail_for_field::<F, D>(u64::from(z_inf_norm))?
    {
        let cyclic_requirement =
            NttCacheKey::from_matrix_shape(D, n_a, z.len(), NttTransformDomain::Cyclic)?;
        let cyclic_rows =
            prepared.with_shared_cyclic_ntt::<D, _>(cyclic_requirement, |cyclic_ntt| {
                // SAFETY: the caller guarantees the optional Z backing extent.
                match unsafe {
                    centered_cyclic_rows::<F, D>(cyclic_ntt, n_a, z, z_backing_bytes, z_inf_norm)
                } {
                    Some(res) => res.map(Some),
                    None => Ok(None),
                }
            })?;
        if let Some(rows) = cyclic_rows {
            return Ok((rows, true));
        }
    }
    let rows = relation_b_a_rows(
        backend,
        prepared,
        &[],
        z,
        z_inf_norm,
        RingSwitchRelationPlan {
            n_d: 0,
            n_b: 0,
            n_a,
            log_basis_open: 1,
            log_basis_outer: 1,
        },
    )?;
    Ok((rows.a_quotients, false))
}

pub(crate) fn relation_b_a_rows<F: Field + CanonicalEncoding, E, const D: usize>(
    backend: &CpuBackend<F, E>,
    prepared: &CpuPreparedSetup<F>,
    t_hat: &[[i8; D]],
    z: &[[i32; D]],
    z_inf_norm: u32,
    plan: RingSwitchRelationPlan,
) -> Result<FusedQuotientRows<F, D>, AkitaError> {
    let extent = fused_quotient_matrix_extent(plan.n_b, t_hat.len(), plan.n_a, z.len())?;
    if extent == 0 {
        return Ok(FusedQuotientRows {
            b_cyclic: Vec::new(),
            a_quotients: Vec::new(),
        });
    }
    if backend.ntt_operation_uses_cache(NttOperationCluster::RingSwitch, extent) {
        return cached_b_a_rows(prepared, t_hat, z, z_inf_norm, plan);
    }
    let view = prepared
        .expanded
        .shared_matrix()
        .ring_view::<D>(1, extent)?;
    fused_split_eq_quotients_streamed_prover_bounds(
        view.as_slice(),
        plan.n_b,
        plan.n_a,
        t_hat,
        z,
        z_inf_norm,
        plan.log_basis_outer,
    )
}

impl<F, E, const D: usize> RingSwitchRelationKernel<RingSwitchRelationView<'_, D>, F, D>
    for CpuBackend<F, E>
where
    F: Field + CanonicalEncoding,
{
    fn relation_rows(
        &self,
        prepared: &Self::PreparedSetup,
        source: RingSwitchRelationView<'_, D>,
        plan: RingSwitchRelationPlan,
    ) -> Result<RingSwitchRelationRows<F, D>, AkitaError>
    where
        F: Field,
    {
        validate_role_shape("D", plan.n_d, source.e_hat.len())?;
        validate_role_shape("B", plan.n_b, source.t_hat.len())?;
        if plan.n_a != 0 {
            return Err(AkitaError::InvalidInput(
                "A-side rows require an accepted fold handle".into(),
            ));
        }
        let d_extent = digit_relation_matrix_extent(plan.n_d, source.e_hat.len())?;
        let b_a_extent = fused_quotient_matrix_extent(plan.n_b, source.t_hat.len(), 0, 0)?;
        let stream_extent = d_extent.max(b_a_extent);
        if !self.ntt_operation_uses_cache(NttOperationCluster::RingSwitch, stream_extent) {
            let view = prepared
                .expanded
                .shared_matrix()
                .ring_view::<D>(1, stream_extent)?;
            let d_rows = if plan.n_d == 0 {
                DigitRelationRows {
                    negacyclic: Vec::new(),
                    cyclic: Vec::new(),
                }
            } else {
                digit_relation_rows_streamed_prover_bounds(
                    view.as_slice(),
                    plan.n_d,
                    source.e_hat,
                    plan.log_basis_open,
                )?
            };
            let rows = relation_b_a_rows(self, prepared, source.t_hat, &[], 0, plan)?;
            return Ok(RingSwitchRelationRows {
                d_negacyclic: d_rows.negacyclic,
                d_cyclic: d_rows.cyclic,
                b_cyclic: rows.b_cyclic,
                a_quotients: rows.a_quotients,
            });
        }

        let d_rows = if plan.n_d == 0 {
            DigitRelationRows {
                negacyclic: Vec::new(),
                cyclic: Vec::new(),
            }
        } else {
            let negacyclic_requirement = NttCacheKey::from_matrix_shape(
                D,
                plan.n_d,
                source.e_hat.len(),
                NttTransformDomain::Negacyclic,
            )?;
            let cyclic_requirement = NttCacheKey::from_matrix_shape(
                D,
                plan.n_d,
                source.e_hat.len(),
                NttTransformDomain::Cyclic,
            )?;
            prepared.with_shared_ntt::<D, _>(negacyclic_requirement, |negacyclic_ntt| {
                prepared.with_shared_cyclic_ntt::<D, _>(cyclic_requirement, |cyclic_ntt| {
                    digit_relation_rows_cached_prover_bounds(
                        negacyclic_ntt,
                        cyclic_ntt,
                        plan.n_d,
                        source.e_hat,
                        plan.log_basis_open,
                    )
                })
            })?
        };

        let (b_cyclic, a_quotients) = if b_a_extent == 0 {
            (Vec::new(), Vec::new())
        } else {
            let rows = relation_b_a_rows(self, prepared, source.t_hat, &[], 0, plan)?;
            (rows.b_cyclic, rows.a_quotients)
        };
        Ok(RingSwitchRelationRows {
            d_negacyclic: d_rows.negacyclic,
            d_cyclic: d_rows.cyclic,
            b_cyclic,
            a_quotients,
        })
    }

    unsafe fn relation_b_multi_slice_cyclic_rows(
        &self,
        prepared: &Self::PreparedSetup,
        t_hat_planes: &[[i8; D]],
        t_hat_backing_bytes: Option<usize>,
        plan: &MultiSliceBPlan<'_>,
    ) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError> {
        let width = plan.geometry.physical_input_width();
        validate_role_shape("B", plan.physical_n_b, width)?;
        let extent = fused_quotient_matrix_extent(plan.physical_n_b, width, 0, 0)?;
        if extent == 0 {
            return Ok(Vec::new());
        }
        if self.ntt_operation_uses_cache(NttOperationCluster::RingSwitch, extent) {
            let cyclic_requirement = NttCacheKey::from_matrix_shape(
                D,
                plan.physical_n_b,
                width,
                NttTransformDomain::Cyclic,
            )?;
            let device_rows =
                prepared.with_shared_cyclic_ntt::<D, _>(cyclic_requirement, |cyclic_ntt| {
                    // SAFETY: the caller guarantees the optional digit-plane backing extent.
                    match unsafe {
                        try_multi_slice_i8_cyclic_rows_device::<F, D>(
                            cyclic_ntt,
                            t_hat_planes,
                            t_hat_backing_bytes,
                            plan,
                        )
                    } {
                        Some(res) => res.map(Some),
                        None => Ok(None),
                    }
                })?;
            if let Some(rows) = device_rows {
                return Ok(rows);
            }
        }
        let geometry = plan.geometry;
        let per_block = geometry.ring_elements_per_block_per_polynomial();
        let max_blocks = geometry.max_blocks_per_slice();
        let stride_per_poly = max_blocks
            .checked_mul(per_block)
            .filter(|&s| s > 0)
            .ok_or_else(|| {
                AkitaError::InvalidSetup("multi-slice B polynomial stride overflow".into())
            })?;
        let num_polys = width / stride_per_poly;
        if num_polys == 0 || num_polys * stride_per_poly != width {
            return Err(AkitaError::InvalidSetup(
                "multi-slice B input width is not a multiple of polynomial slice stride".into(),
            ));
        }
        let num_live_blocks = geometry
            .block_ranges()
            .last()
            .map(|r| r.end)
            .ok_or_else(|| AkitaError::Internal("B commitment has no slices".into()))?;
        let expected_planes = num_live_blocks
            .checked_mul(per_block)
            .ok_or_else(|| AkitaError::Internal("B slice plane count overflow".into()))?;
        if plan.planes_per_claim != expected_planes
            || t_hat_planes.len() != num_polys.saturating_mul(plan.planes_per_claim)
        {
            return Err(AkitaError::Internal(
                "multi-slice B digit planes disagree with slice geometry".into(),
            ));
        }
        let slice_plan = RingSwitchRelationPlan {
            n_d: 0,
            n_b: plan.physical_n_b,
            n_a: 0,
            log_basis_open: 1,
            log_basis_outer: plan.log_basis_outer,
        };
        let mut out = Vec::with_capacity(geometry.slice_count().get() * plan.physical_n_b);
        let mut slice_buf = vec![[0i8; D]; width];
        for range in geometry.block_ranges() {
            slice_buf.fill([0i8; D]);
            let live = range.len() * per_block;
            for poly in 0..num_polys {
                let src = poly * plan.planes_per_claim + range.start * per_block;
                let dst = poly * stride_per_poly;
                slice_buf[dst..dst + live].copy_from_slice(&t_hat_planes[src..src + live]);
            }
            let rows = relation_b_a_rows(self, prepared, &slice_buf, &[], 0, slice_plan)?;
            out.extend(rows.b_cyclic);
        }
        Ok(out)
    }
}
