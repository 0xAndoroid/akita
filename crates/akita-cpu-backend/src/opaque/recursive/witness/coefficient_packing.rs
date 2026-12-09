use super::{RecursiveWitnessFlat, SuffixWitnessBatchView};
use crate::arithmetic::coefficient_packing::{
    FusedPackingWeights, PackedDigitsPackingInput, COEFFICIENT_PACKING_DEVICE,
};
use crate::opaque::{
    CpuBackend, SubringCoefficientPackingBatchKernel, SubringCoefficientPackingPartials,
    SubringCoefficientPackingPlan,
};
use crate::sources::block_digits::PackedDigits;
use crate::sources::dense::seam_packing_partials;
use crate::{as_fp128_slice, cast_fp128_vec};
use akita_error::AkitaError;
use akita_types::{FpExtEncoding, SubringCoefficientPackingTables};
use jolt_field::{CanonicalEncoding, ExtField, Field, MulBaseUnreduced, Prime128Offset6A23801F};
use std::any::TypeId;

fn try_device_suffix_partials<F, E, const D: usize>(
    witness: &RecursiveWitnessFlat,
    tables: &SubringCoefficientPackingTables<E>,
) -> Option<Result<SubringCoefficientPackingPartials<F>, AkitaError>>
where
    F: Field + CanonicalEncoding + 'static,
    E: ExtField<F> + FpExtEncoding<F> + 'static,
{
    if E::DEGREE != 1 || TypeId::of::<F>() != TypeId::of::<Prime128Offset6A23801F>() {
        return None;
    }
    let device = COEFFICIENT_PACKING_DEVICE.get()?;
    let position_weights = as_fp128_slice(tables.position_weights())?;
    let packing_weights = as_fp128_slice(tables.packing_weights())?;
    let view = match witness.view::<F, D>() {
        Ok(view) => view,
        Err(err) => return Some(Err(err)),
    };
    let (storage, backing_bytes, device_cache, digit_start, stored_len) =
        view.digits.raw_page_aligned_storage()?;
    if digit_start != 0 || view.live_coeff_len > stored_len {
        return None;
    }
    let plan = SubringCoefficientPackingPlan { tables };
    if let Err(err) = plan.validate::<D>(view.num_vars()) {
        return Some(Err(err));
    }
    let point = tables.point();
    let geometry = point.geometry();
    if E::DEGREE != geometry.extension_degree() {
        return Some(Err(AkitaError::InvalidSetup(
            "coefficient-packing field extension degree mismatch".into(),
        )));
    }
    if view.live_ring_elems != point.num_live_positions() {
        return Some(Err(AkitaError::InvalidSize {
            expected: point.num_live_positions(),
            actual: view.live_ring_elems,
        }));
    }
    let input = PackedDigitsPackingInput {
        storage,
        backing_bytes,
        device_cache,
        bit_width: view.digits.bit_width(),
        live_coeff_len: view.live_coeff_len,
        num_live_positions: point.num_live_positions(),
        ring_d: D,
        subring_dimension: geometry.challenge_subring_dimension(),
        positions_per_block: point.num_positions_per_block(),
        num_live_blocks: point.num_live_blocks(),
        position_weights,
        packing_weights,
    };
    // SAFETY: `view.digits.raw_page_aligned_storage()` comes from an immutable
    // `PageAlignedBuffer<u8>` whose `device_cache` drops strictly before its pages.
    let result = unsafe { device.packed_digits_fp128_partials(&input) }?;
    Some(result.and_then(|coords| {
        SubringCoefficientPackingPartials::new(
            geometry,
            point.num_live_blocks(),
            cast_fp128_vec::<F>(coords),
        )
    }))
}

pub(crate) fn suffix_witness_coefficient_packing_partials<F, E, const D: usize>(
    witness: &RecursiveWitnessFlat,
    fused_weights: &FusedPackingWeights<'_, E>,
) -> Result<SubringCoefficientPackingPartials<F>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + FpExtEncoding<F> + MulBaseUnreduced<F> + 'static,
{
    if let Some(device_res) = try_device_suffix_partials::<F, E, D>(witness, fused_weights.tables())
    {
        return device_res;
    }
    suffix_witness_coefficient_packing_partials_portable::<F, E, D>(witness, fused_weights)
}

fn suffix_witness_coefficient_packing_partials_portable<F, E, const D: usize>(
    witness: &RecursiveWitnessFlat,
    fused_weights: &FusedPackingWeights<'_, E>,
) -> Result<SubringCoefficientPackingPartials<F>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + FpExtEncoding<F> + MulBaseUnreduced<F>,
{
    let point = fused_weights.tables().point();
    let view = witness.view::<F, D>()?;
    if view.live_ring_elems != point.num_live_positions() {
        return Err(AkitaError::InvalidSize {
            expected: point.num_live_positions(),
            actual: view.live_ring_elems,
        });
    }
    let coordinates = seam_packing_partials::<F, E, _, D>(
        &PackedDigits {
            digits: view.digits,
            num_rings: view.live_ring_elems,
        },
        view.live_coeff_len,
        view.num_vars(),
        fused_weights,
    )?;
    SubringCoefficientPackingPartials::new(point.geometry(), point.num_live_blocks(), coordinates)
}

fn suffix_witness_batch_partials<F, E, const D: usize>(
    witnesses: &[&RecursiveWitnessFlat],
    tables: &SubringCoefficientPackingTables<E>,
) -> Result<Vec<SubringCoefficientPackingPartials<F>>, AkitaError>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + FpExtEncoding<F> + MulBaseUnreduced<F> + 'static,
{
    let mut results = Vec::with_capacity(witnesses.len());
    let mut fused_weights: Option<FusedPackingWeights<'_, E>> = None;
    for &witness in witnesses {
        if let Some(device_res) = try_device_suffix_partials::<F, E, D>(witness, tables) {
            results.push(device_res?);
            continue;
        }
        let fused = match fused_weights.as_ref() {
            Some(fused) => fused,
            None => fused_weights.insert(FusedPackingWeights::new(tables)?),
        };
        results.push(suffix_witness_coefficient_packing_partials_portable::<
            F,
            E,
            D,
        >(witness, fused)?);
    }
    Ok(results)
}

impl<F, E, const D: usize>
    SubringCoefficientPackingBatchKernel<SuffixWitnessBatchView<'_, F, D>, F, E, D>
    for CpuBackend<F, E>
where
    F: Field + CanonicalEncoding,
    E: ExtField<F> + FpExtEncoding<F> + MulBaseUnreduced<F> + 'static,
{
    fn coefficient_packing_partials_batch(
        &self,
        _prepared: Option<&Self::PreparedSetup>,
        source: SuffixWitnessBatchView<'_, F, D>,
        plan: SubringCoefficientPackingPlan<'_, E>,
    ) -> Result<Vec<SubringCoefficientPackingPartials<F>>, AkitaError> {
        suffix_witness_batch_partials::<F, E, D>(&source.polys, plan.tables)
    }
}
