use super::*;
use crate::arithmetic::CyclicNttBaseView;
use akita_algebra::ntt::prime::MontCoeff;
use akita_params::CommitmentSliceGeometry;
use std::ops::Range;

mod planning;
mod tail;
pub(crate) use planning::fused_quotient_matrix_extent;
#[cfg(test)]
pub(super) use planning::fused_test_plan_route;
use planning::*;

pub use tail::centered_quotient_rows_with_i16_tail;

/// Minimum number of Rayon work-units for the fused one-shot kernel.
const MIN_FUSED_TILES: usize = 30;
#[cfg(target_arch = "aarch64")]
const FUSED_L2_CACHE_BYTES: usize = 4 * 1024 * 1024;
#[cfg(not(target_arch = "aarch64"))]
const FUSED_L2_CACHE_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FusedQuotientRows<F: Field, const D: usize> {
    pub(crate) b_cyclic: Vec<CyclotomicRing<F, D>>,
    pub(crate) a_quotients: Vec<CyclotomicRing<F, D>>,
}

struct FusedNttAccumulators<W: PrimeWidth, const K: usize, const D: usize> {
    b: Vec<CyclotomicCrtNtt<W, K, D>>,
    a_negacyclic: Vec<CyclotomicCrtNtt<W, K, D>>,
    a_cyclic: Vec<CyclotomicCrtNtt<W, K, D>>,
}

enum FusedMatrixSource<'a, F: Field, W: PrimeWidth, const K: usize, const D: usize> {
    Cached {
        negacyclic: &'a [CyclotomicCrtNtt<W, K, D>],
        cyclic: &'a [CyclotomicCrtNtt<W, K, D>],
    },
    Field(&'a [CyclotomicRing<F, D>]),
}

impl<'a, F, W, const K: usize, const D: usize> FusedMatrixSource<'a, F, W, K, D>
where
    F: Field + CanonicalEncoding,
    W: PrimeWidth,
{
    fn validate(&self, plan: FusedQuotientPlan) -> Result<(), AkitaError> {
        let (cyclic_len, negacyclic_len) = match self {
            Self::Cached { negacyclic, cyclic } => (cyclic.len(), negacyclic.len()),
            Self::Field(source) => (source.len(), source.len()),
        };
        if cyclic_len < plan.matrix_extent {
            return Err(AkitaError::InvalidSetup(format!(
                "fused quotient cyclic matrix needs {} elements, got {cyclic_len}",
                plan.matrix_extent
            )));
        }
        let negacyclic_extent = plan.n_a.checked_mul(plan.z_len).ok_or_else(|| {
            AkitaError::InvalidSetup("fused quotient negacyclic extent overflow".into())
        })?;
        if negacyclic_len < negacyclic_extent {
            return Err(AkitaError::InvalidSetup(format!(
                "fused quotient negacyclic matrix needs {negacyclic_extent} elements, got {negacyclic_len}"
            )));
        }
        Ok(())
    }

    /// Prefetches one column of a `rows`-by-`width` cached matrix: its cyclic
    /// entries, plus the negacyclic ones when `pair` is set.
    ///
    /// Run-batched kernels read a whole run of entries only after
    /// transforming the run's right-hand sides; prefetching each column before
    /// its transform overlaps those loads with the transform.
    #[inline(always)]
    fn prefetch_column(&self, rows: usize, width: usize, column: usize, pair: bool) {
        if let Self::Cached { negacyclic, cyclic } = self {
            for row in 0..rows {
                let index = row * width + column;
                cyclic[index].prefetch();
                if pair {
                    negacyclic[index].prefetch();
                }
            }
        }
    }

    /// Adds `matrix[row, column_start..] · rhs` in cyclic form into each row
    /// accumulator of a `width`-column matrix.
    #[inline(always)]
    fn accumulate_cyclic_run(
        &self,
        accs: &mut [CyclotomicCrtNtt<W, K, D>],
        width: usize,
        column_start: usize,
        rhs: &[CyclotomicCrtNtt<W, K, D>],
        params: &CrtNttParamSet<W, K, D>,
    ) {
        for (row, acc) in accs.iter_mut().enumerate() {
            let start = row * width + column_start;
            match self {
                Self::Cached { cyclic, .. } => {
                    acc.add_assign_pointwise_dot(&cyclic[start..start + rhs.len()], rhs, params);
                }
                Self::Field(source) => {
                    for (entry, rhs) in source[start..start + rhs.len()].iter().zip(rhs) {
                        let lhs = CyclotomicCrtNtt::from_ring_cyclic(entry, params);
                        acc.add_assign_pointwise_mul(&lhs, rhs, params);
                    }
                }
            }
        }
    }

    /// Adds the negacyclic and cyclic products of `matrix[row, column_start..]`
    /// with the paired right-hand sides into each row's accumulators.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn accumulate_pair_run(
        &self,
        neg_accs: &mut [CyclotomicCrtNtt<W, K, D>],
        cyc_accs: &mut [CyclotomicCrtNtt<W, K, D>],
        width: usize,
        column_start: usize,
        rhs_neg: &[CyclotomicCrtNtt<W, K, D>],
        rhs_cyc: &[CyclotomicCrtNtt<W, K, D>],
        params: &CrtNttParamSet<W, K, D>,
    ) {
        for (row, (neg_acc, cyc_acc)) in neg_accs.iter_mut().zip(cyc_accs).enumerate() {
            let columns = row * width + column_start..row * width + column_start + rhs_neg.len();
            match self {
                Self::Cached { negacyclic, cyclic } => {
                    neg_acc.add_assign_pointwise_dot(&negacyclic[columns.clone()], rhs_neg, params);
                    cyc_acc.add_assign_pointwise_dot(&cyclic[columns], rhs_cyc, params);
                }
                Self::Field(source) => {
                    for ((entry, rhs_neg), rhs_cyc) in
                        source[columns].iter().zip(rhs_neg).zip(rhs_cyc)
                    {
                        let (neg, cyc) =
                            CyclotomicCrtNtt::from_ring_pair_with_params(entry, params);
                        neg_acc.add_assign_pointwise_mul(&neg, rhs_neg, params);
                        cyc_acc.add_assign_pointwise_mul(&cyc, rhs_cyc, params);
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn field_ring(&self, index: usize, params: &CrtNttParamSet<W, K, D>) -> CyclotomicRing<F, D> {
        match self {
            Self::Cached { negacyclic, .. } => negacyclic[index].to_ring(params),
            Self::Field(source) => source[index],
        }
    }
}

/// Fused column-tiled kernel for the B and A split-eq mat-vec products.
///
/// The two products share the same coefficient matrix but use independent row
/// counts and packed widths. A column tile reuses cached entries when their
/// active prefixes overlap.
fn fused_split_eq_quotients_with_params<
    F: Field + CanonicalEncoding,
    W: PrimeWidth,
    const K: usize,
    const D: usize,
>(
    source: FusedMatrixSource<'_, F, W, K, D>,
    t_hat: &[[i8; D]],
    z_folded_rings: &[[i32; D]],
    plan: FusedQuotientPlan,
    params: &CrtNttParamSet<W, K, D>,
) -> Result<FusedQuotientRows<F, D>, AkitaError> {
    source.validate(plan)?;
    if plan.max_col == 0 {
        return Ok(FusedQuotientRows {
            b_cyclic: vec![CyclotomicRing::<F, D>::zero(); plan.n_b],
            a_quotients: vec![CyclotomicRing::<F, D>::zero(); plan.n_a],
        });
    }

    if plan.is_one_shot() {
        return Ok(fused_split_eq_quotients_one_shot(
            &source,
            t_hat,
            z_folded_rings,
            plan,
            params,
        ));
    }

    let t_chunk_width = plan.t_chunk_width.ok_or_else(|| {
        AkitaError::InvalidSetup("CRT parameters cannot represent one t_hat term".to_string())
    })?;
    let (b_result, a_result) = cfg_join!(
        || accumulate_cyclic_i8_rows(&source, t_hat, plan, t_chunk_width, params),
        || accumulate_centered_quotient_rows(&source, z_folded_rings, plan, params)
    );

    Ok(FusedQuotientRows {
        b_cyclic: b_result,
        a_quotients: a_result,
    })
}

/// Transforms one centered row into its negacyclic and cyclic CRT+NTT forms.
///
/// # Safety
///
/// When `lut` is present, every coefficient of `row` must lie within the
/// inclusive bound the LUT was built for.
#[inline(always)]
unsafe fn centered_pair_ntt<W: PrimeWidth, const K: usize, const D: usize>(
    row: &[i32; D],
    params: &CrtNttParamSet<W, K, D>,
    lut: Option<&CenteredMontLut<W, K>>,
) -> (CyclotomicCrtNtt<W, K, D>, CyclotomicCrtNtt<W, K, D>) {
    match lut {
        // SAFETY: the caller guarantees `row` fits the LUT bound.
        Some(lut) => unsafe {
            CyclotomicCrtNtt::from_centered_i32_pair_with_lut_unchecked(row, params, lut)
        },
        None => CyclotomicCrtNtt::from_centered_i32_pair_with_params(row, params),
    }
}

struct CyclicRunScratch<W: PrimeWidth, const K: usize, const D: usize> {
    rhs: Vec<CyclotomicCrtNtt<W, K, D>>,
}

impl<W: PrimeWidth, const K: usize, const D: usize> CyclicRunScratch<W, K, D> {
    fn new(batch: usize) -> Self {
        Self {
            rhs: Vec::with_capacity(batch),
        }
    }
}

struct PairedRunScratch<W: PrimeWidth, const K: usize, const D: usize> {
    neg: Vec<CyclotomicCrtNtt<W, K, D>>,
    cyc: Vec<CyclotomicCrtNtt<W, K, D>>,
}

impl<W: PrimeWidth, const K: usize, const D: usize> PairedRunScratch<W, K, D> {
    fn new(batch: usize) -> Self {
        Self {
            neg: Vec::with_capacity(batch),
            cyc: Vec::with_capacity(batch),
        }
    }
}

/// The same zero-skipping, prefetch/transform, then row-major dot schedule is
/// used by both a one-shot tile and a capacity-limited CRT chunk.
// Keep the hot-loop inputs explicit, as in the paired run helper below.
#[allow(clippy::too_many_arguments)]
fn accumulate_cyclic_i8_runs<
    F: Field + CanonicalEncoding,
    W: PrimeWidth,
    const K: usize,
    const D: usize,
>(
    source: &FusedMatrixSource<'_, F, W, K, D>,
    rhs: &[[i8; D]],
    rows: usize,
    range: Range<usize>,
    lut: &DigitMontLut<W, K>,
    accs: &mut [CyclotomicCrtNtt<W, K, D>],
    scratch: &mut CyclicRunScratch<W, K, D>,
    params: &CrtNttParamSet<W, K, D>,
) {
    let width = rhs.len();
    let zero = CyclotomicCrtNtt::<W, K, D>::zero();
    for_each_nonzero_column_run(
        range,
        params.pointwise_dot_batch_size(),
        |j| is_zero_plane(&rhs[j]),
        |run| {
            while scratch.rhs.len() < run.len() {
                scratch.rhs.push(zero.clone());
            }
            for (offset, j) in run.clone().enumerate() {
                source.prefetch_column(rows, width, j, false);
                scratch.rhs[offset].assign_i8_cyclic_with_lut(&rhs[j], params, lut);
            }
            source.accumulate_cyclic_run(accs, width, run.start, &scratch.rhs[..run.len()], params);
        },
    );
}

/// Optional second CRT profile used when a centered product needs the i16
/// tail. Its scratch lives alongside the base scratch for the whole chunk.
struct TailPairRuns<'a, const D: usize> {
    neg: &'a [CyclotomicCrtNtt<i16, 1, D>],
    cyc: &'a [CyclotomicCrtNtt<i16, 1, D>],
    neg_accs: &'a mut [CyclotomicCrtNtt<i16, 1, D>],
    cyc_accs: &'a mut [CyclotomicCrtNtt<i16, 1, D>],
    scratch: &'a mut PairedRunScratch<i16, 1, D>,
    params: &'a CrtNttParamSet<i16, 1, D>,
}

#[allow(clippy::too_many_arguments)]
fn accumulate_centered_pair_runs<
    F: Field + CanonicalEncoding,
    W: PrimeWidth,
    const K: usize,
    const D: usize,
>(
    source: &FusedMatrixSource<'_, F, W, K, D>,
    rhs: &[[i32; D]],
    rows: usize,
    range: Range<usize>,
    lut: Option<&CenteredMontLut<W, K>>,
    neg_accs: &mut [CyclotomicCrtNtt<W, K, D>],
    cyc_accs: &mut [CyclotomicCrtNtt<W, K, D>],
    scratch: &mut PairedRunScratch<W, K, D>,
    mut tail: Option<&mut TailPairRuns<'_, D>>,
    params: &CrtNttParamSet<W, K, D>,
) {
    let width = rhs.len();
    for_each_nonzero_column_run(
        range,
        params.pointwise_dot_batch_size(),
        |j| is_zero_centered_row(&rhs[j]),
        |run| {
            scratch.neg.clear();
            scratch.cyc.clear();
            if let Some(extra) = tail.as_deref_mut() {
                extra.scratch.neg.clear();
                extra.scratch.cyc.clear();
            }
            for j in run.clone() {
                source.prefetch_column(rows, width, j, true);
                if let Some(extra) = tail.as_deref_mut() {
                    for row in 0..rows {
                        let index = row * width + j;
                        extra.neg[index].prefetch();
                        extra.cyc[index].prefetch();
                    }
                }
                // SAFETY: callers construct `lut` from the maximum absolute
                // coefficient of the rows covered by `range`.
                let (neg, cyc) = unsafe { centered_pair_ntt(&rhs[j], params, lut) };
                scratch.neg.push(neg);
                scratch.cyc.push(cyc);
                if let Some(extra) = tail.as_deref_mut() {
                    let (neg, cyc) =
                        CyclotomicCrtNtt::from_centered_i32_pair_with_params(&rhs[j], extra.params);
                    extra.scratch.neg.push(neg);
                    extra.scratch.cyc.push(cyc);
                }
            }
            source.accumulate_pair_run(
                neg_accs,
                cyc_accs,
                width,
                run.start,
                &scratch.neg,
                &scratch.cyc,
                params,
            );
            if let Some(extra) = tail.as_deref_mut() {
                for (row, (neg_acc, cyc_acc)) in extra
                    .neg_accs
                    .iter_mut()
                    .zip(extra.cyc_accs.iter_mut())
                    .enumerate()
                {
                    let columns = row * width + run.start..row * width + run.end;
                    neg_acc.add_assign_pointwise_dot(
                        &extra.neg[columns.clone()],
                        &extra.scratch.neg,
                        extra.params,
                    );
                    cyc_acc.add_assign_pointwise_dot(
                        &extra.cyc[columns],
                        &extra.scratch.cyc,
                        extra.params,
                    );
                }
            }
        },
    );
}

fn fused_split_eq_quotients_one_shot<
    F: Field + CanonicalEncoding,
    W: PrimeWidth,
    const K: usize,
    const D: usize,
>(
    source: &FusedMatrixSource<'_, F, W, K, D>,
    t_hat: &[[i8; D]],
    z_folded_rings: &[[i32; D]],
    plan: FusedQuotientPlan,
    params: &CrtNttParamSet<W, K, D>,
) -> FusedQuotientRows<F, D> {
    let digit_lut = (plan.t_len != 0)
        .then(|| DigitMontLut::<W, K>::new_with_digit_bound(params, plan.t_digit_abs_bound));
    let centered_lut = (plan.z_len != 0 && plan.z_bounds.lut <= u64::from(CENTERED_LUT_MAX_ABS))
        .then(|| CenteredMontLut::<W, K>::new(params, plan.z_bounds.lut as i32));
    let tw = fused_tile_width(plan, params);
    let num_tiles = plan.max_col.div_ceil(tw);
    let zero = CyclotomicCrtNtt::<W, K, D>::zero();
    let dot_batch = params.pointwise_dot_batch_size();

    let accs = cfg_fold_reduce!(
        0..num_tiles,
        || FusedNttAccumulators {
            b: vec![zero.clone(); plan.n_b],
            a_negacyclic: vec![zero.clone(); plan.n_a],
            a_cyclic: vec![zero.clone(); plan.n_a],
        },
        |mut accs: FusedNttAccumulators<W, K, D>, tile_idx| {
            let tile_start = tile_idx * tw;
            let tile_end = (tile_start + tw).min(plan.max_col);
            let mut cyclic_scratch = CyclicRunScratch::new(dot_batch);
            let mut pair_scratch = PairedRunScratch::new(dot_batch);

            if let Some(lut) = digit_lut.as_ref() {
                accumulate_cyclic_i8_runs(
                    source,
                    t_hat,
                    plan.n_b,
                    tile_start..tile_end.min(plan.t_len),
                    lut,
                    &mut accs.b,
                    &mut cyclic_scratch,
                    params,
                );
            }

            accumulate_centered_pair_runs(
                source,
                z_folded_rings,
                plan.n_a,
                tile_start..tile_end.min(plan.z_len),
                centered_lut.as_ref(),
                &mut accs.a_negacyclic,
                &mut accs.a_cyclic,
                &mut pair_scratch,
                None,
                params,
            );
            accs
        },
        |mut a: FusedNttAccumulators<W, K, D>, b| {
            for r in 0..plan.n_b {
                add_ntt_into(&mut a.b[r], &b.b[r], params);
            }
            for r in 0..plan.n_a {
                add_ntt_into(&mut a.a_negacyclic[r], &b.a_negacyclic[r], params);
                add_ntt_into(&mut a.a_cyclic[r], &b.a_cyclic[r], params);
            }
            a
        }
    );

    let b_result = accs
        .b
        .into_iter()
        .map(|acc| acc.to_ring_cyclic(params))
        .collect();
    let a_result = accs
        .a_negacyclic
        .into_iter()
        .zip(accs.a_cyclic)
        .map(|(neg_acc, cyc_acc)| {
            let neg_ring: CyclotomicRing<F, D> = neg_acc.to_ring(params);
            let cyc_ring: CyclotomicRing<F, D> = cyc_acc.to_ring_cyclic(params);
            quotient_from_cyclic_and_negacyclic(&cyc_ring, &neg_ring)
        })
        .collect();

    FusedQuotientRows {
        b_cyclic: b_result,
        a_quotients: a_result,
    }
}

/// Streamed counterpart of [`fused_split_eq_quotients_prover_bounds`].
///
/// Entries stream from `flat`, A's field-form prefix covering every product's
/// `rows x width` extent. Roles that exceed one CRT accumulator are reduced in
/// capacity-safe chunks. If the selected protocol CRT profile cannot represent
/// one centered quotient term, the shared arithmetic falls back to exact
/// field-ring multiplication, matching the cached route's acceptance set.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fused_split_eq_quotients_streamed_prover_bounds<
    F: Field + CanonicalEncoding,
    const D: usize,
>(
    source: &[CyclotomicRing<F, D>],
    n_b: usize,
    n_a: usize,
    t_hat: &[[i8; D]],
    z_folded_rings: &[[i32; D]],
    z_folded_max_abs: u32,
    log_basis_outer: u32,
) -> Result<FusedQuotientRows<F, D>, AkitaError> {
    let t_digit_abs_bound = fused_quotient_digit_bound(log_basis_outer)?;
    macro_rules! run {
        ($params:expr) => {{
            let params = $params;
            let plan = plan_fused_quotients::<F, _, _, D>(
                t_hat,
                z_folded_rings,
                n_b,
                n_a,
                z_folded_max_abs,
                t_digit_abs_bound,
                &params,
            )?;
            fused_split_eq_quotients_with_params(
                FusedMatrixSource::Field(source),
                t_hat,
                z_folded_rings,
                plan,
                &params,
            )
        }};
    }
    match select_crt_ntt_params::<F, D>()? {
        ProtocolCrtNttParams::Q32(params)
            if const { crt_profile_selectable::<F>(CrtNttProfile::Q32) } =>
        {
            run!(params)
        }
        ProtocolCrtNttParams::Q64(params)
            if const { crt_profile_selectable::<F>(CrtNttProfile::Q64) } =>
        {
            run!(params)
        }
        ProtocolCrtNttParams::Q128(params)
            if const { crt_profile_selectable::<F>(CrtNttProfile::Q128) } =>
        {
            run!(params)
        }
        _ => Err(unselectable_crt_profile_error::<F>()),
    }
}

fn accumulate_cyclic_i8_rows<
    F: Field + CanonicalEncoding,
    W: PrimeWidth,
    const K: usize,
    const D: usize,
>(
    source: &FusedMatrixSource<'_, F, W, K, D>,
    rhs: &[[i8; D]],
    plan: FusedQuotientPlan,
    chunk_width: usize,
    params: &CrtNttParamSet<W, K, D>,
) -> Vec<CyclotomicRing<F, D>> {
    let (num_rows, rhs_len, rhs_abs_bound) = (plan.n_b, plan.t_len, plan.t_digit_abs_bound);
    if num_rows == 0 {
        return vec![];
    }
    if rhs_len == 0 {
        return vec![CyclotomicRing::<F, D>::zero(); num_rows];
    }

    let num_chunks = rhs_len.div_ceil(chunk_width);
    let lut = DigitMontLut::<W, K>::new_with_digit_bound(params, rhs_abs_bound);
    let dot_batch = params.pointwise_dot_batch_size();

    cfg_fold_reduce!(
        0..num_chunks,
        || vec![CyclotomicRing::<F, D>::zero(); num_rows],
        |mut out: Vec<CyclotomicRing<F, D>>, chunk_idx| {
            let chunk = FusedQuotientPlan::chunk_range(rhs_len, chunk_width, chunk_idx);
            let mut accs = vec![CyclotomicCrtNtt::<W, K, D>::zero(); num_rows];
            let mut scratch = CyclicRunScratch::new(dot_batch);
            accumulate_cyclic_i8_runs(
                source,
                rhs,
                num_rows,
                chunk,
                &lut,
                &mut accs,
                &mut scratch,
                params,
            );

            for (dst, acc) in out.iter_mut().zip(accs) {
                *dst += acc.to_ring_cyclic(params);
            }
            out
        },
        |mut a: Vec<CyclotomicRing<F, D>>, b| {
            for (dst, src) in a.iter_mut().zip(b) {
                *dst += src;
            }
            a
        }
    )
}

fn centered_i32_ring<F: Field + CanonicalEncoding, const D: usize>(
    coeffs: &[i32; D],
) -> CyclotomicRing<F, D> {
    CyclotomicRing::from_coefficients(from_fn(|k| F::from_i64(coeffs[k] as i64)))
}

fn accumulate_centered_quotient_rows<
    F: Field + CanonicalEncoding,
    W: PrimeWidth,
    const K: usize,
    const D: usize,
>(
    source: &FusedMatrixSource<'_, F, W, K, D>,
    z_folded_rings: &[[i32; D]],
    plan: FusedQuotientPlan,
    params: &CrtNttParamSet<W, K, D>,
) -> Vec<CyclotomicRing<F, D>> {
    let num_rows = plan.n_a;
    if num_rows == 0 {
        return vec![];
    }
    if plan.z_len == 0 {
        return vec![CyclotomicRing::<F, D>::zero(); num_rows];
    }

    if plan.z_bounds.lut == 0 {
        return vec![CyclotomicRing::<F, D>::zero(); num_rows];
    }

    let Some(chunk_width) = plan.z_chunk_width else {
        return accumulate_centered_quotient_rows_field(source, z_folded_rings, plan, params);
    };
    let centered_lut = (plan.z_bounds.lut <= u64::from(CENTERED_LUT_MAX_ABS))
        .then(|| CenteredMontLut::<W, K>::new(params, plan.z_bounds.lut as i32));
    let num_chunks = plan.z_len.div_ceil(chunk_width);
    let dot_batch = params.pointwise_dot_batch_size();

    cfg_fold_reduce!(
        0..num_chunks,
        || vec![CyclotomicRing::<F, D>::zero(); num_rows],
        |mut out: Vec<CyclotomicRing<F, D>>, chunk_idx| {
            let chunk = FusedQuotientPlan::chunk_range(plan.z_len, chunk_width, chunk_idx);
            let mut neg_accs = vec![CyclotomicCrtNtt::<W, K, D>::zero(); num_rows];
            let mut cyc_accs = vec![CyclotomicCrtNtt::<W, K, D>::zero(); num_rows];
            let mut scratch = PairedRunScratch::new(dot_batch);
            accumulate_centered_pair_runs(
                source,
                z_folded_rings,
                num_rows,
                chunk,
                centered_lut.as_ref(),
                &mut neg_accs,
                &mut cyc_accs,
                &mut scratch,
                None,
                params,
            );

            for ((dst, neg_acc), cyc_acc) in out.iter_mut().zip(neg_accs).zip(cyc_accs) {
                let neg_ring: CyclotomicRing<F, D> = neg_acc.to_ring(params);
                let cyc_ring: CyclotomicRing<F, D> = cyc_acc.to_ring_cyclic(params);
                *dst += quotient_from_cyclic_and_negacyclic(&cyc_ring, &neg_ring);
            }
            out
        },
        |mut a: Vec<CyclotomicRing<F, D>>, b| {
            for (dst, src) in a.iter_mut().zip(b) {
                *dst += src;
            }
            a
        }
    )
}

fn accumulate_centered_quotient_rows_field<
    F: Field + CanonicalEncoding,
    W: PrimeWidth,
    const K: usize,
    const D: usize,
>(
    source: &FusedMatrixSource<'_, F, W, K, D>,
    z_folded_rings: &[[i32; D]],
    plan: FusedQuotientPlan,
    params: &CrtNttParamSet<W, K, D>,
) -> Vec<CyclotomicRing<F, D>> {
    cfg_into_iter!(0..plan.n_a)
        .map(|row_idx| {
            let mut out = CyclotomicRing::<F, D>::zero();
            for (j, z_folded) in z_folded_rings.iter().enumerate().take(plan.z_len) {
                if is_zero_centered_row(z_folded) {
                    continue;
                }
                let z = centered_i32_ring::<F, D>(z_folded);
                let lhs = source.field_ring(row_idx * plan.z_len + j, params);
                let neg_product = lhs * z;
                let mut cyc_product = CyclotomicRing::<F, D>::zero();
                add_cyclic_product_into(&mut cyc_product, &lhs, &z);
                out += quotient_from_cyclic_and_negacyclic(&cyc_product, &neg_product);
            }
            out
        })
        .collect()
}

/// Fused split-eq quotient kernel dispatching over [`PreparedNttCache`] variants.
///
/// Computes two NTT-cached mat-vec products in a single tiled pass:
/// - B-cyclic: `cyc[0..n_b] · t_hat` (cyclic domain)
/// - A-quotient: `(cyc[0..n_a]·z_cyc − neg[0..n_a]·z_neg) / 2`
///
/// All roles share the same underlying coefficient matrix, but each role uses
/// its own packed row width.
#[tracing::instrument(skip_all, name = "fused_split_eq_quotients")]
#[cfg(test)]
pub(crate) fn fused_split_eq_quotients<F: Field + CanonicalEncoding, const D: usize>(
    slot: &PreparedNttCache<D>,
    n_b: usize,
    n_a: usize,
    t_hat: &[[i8; D]],
    z_folded_rings: &[[i32; D]],
    z_folded_max_abs: u32,
) -> Result<FusedQuotientRows<F, D>, AkitaError> {
    fused_split_eq_quotients_with_digit_bound(
        Some(slot),
        slot.into(),
        n_b,
        n_a,
        t_hat,
        z_folded_rings,
        z_folded_max_abs,
        balanced_digit_abs_bound(6),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn fused_split_eq_quotients_prover_bounds<'a, F: Field + CanonicalEncoding, const D: usize>(
    negacyclic_slot: &PreparedNttCache<D>,
    cyclic_slot: impl Into<CyclicNttSlot<'a, D>>,
    n_b: usize,
    n_a: usize,
    t_hat: &[[i8; D]],
    z_folded_rings: &[[i32; D]],
    z_folded_max_abs: u32,
    log_basis_outer: u32,
) -> Result<FusedQuotientRows<F, D>, AkitaError> {
    let t_digit_abs_bound = fused_quotient_digit_bound(log_basis_outer)?;
    fused_split_eq_quotients_with_digit_bound(
        Some(negacyclic_slot),
        cyclic_slot.into(),
        n_b,
        n_a,
        t_hat,
        z_folded_rings,
        z_folded_max_abs,
        t_digit_abs_bound,
    )
}

pub(crate) fn fused_split_eq_quotients_prover_bounds_cyclic_only<
    'a,
    F: Field + CanonicalEncoding,
    const D: usize,
>(
    cyclic_slot: impl Into<CyclicNttSlot<'a, D>>,
    n_b: usize,
    t_hat: &[[i8; D]],
    log_basis_outer: u32,
) -> Result<FusedQuotientRows<F, D>, AkitaError> {
    let t_digit_abs_bound = fused_quotient_digit_bound(log_basis_outer)?;
    fused_split_eq_quotients_with_digit_bound(
        None,
        cyclic_slot.into(),
        n_b,
        0,
        t_hat,
        &[],
        0,
        t_digit_abs_bound,
    )
}

#[allow(clippy::too_many_arguments)]
fn fused_split_eq_quotients_with_digit_bound<F: Field + CanonicalEncoding, const D: usize>(
    negacyclic_slot: Option<&PreparedNttCache<D>>,
    cyclic_slot: CyclicNttSlot<'_, D>,
    n_b: usize,
    n_a: usize,
    t_hat: &[[i8; D]],
    z_folded_rings: &[[i32; D]],
    z_folded_max_abs: u32,
    t_digit_abs_bound: u64,
) -> Result<FusedQuotientRows<F, D>, AkitaError> {
    macro_rules! run_profile {
        ($profile:ident, $method:ident) => {
            if const { crt_profile_selectable::<F>(CrtNttProfile::$profile) } {
                if let Some(cyc_base) = cyclic_slot.$method() {
                    let params = cyc_base.params;
                    let neg = match negacyclic_slot {
                        Some(slot) => {
                            let nb = slot.$method().ok_or_else(|| {
                                AkitaError::InvalidSetup(
                                    "cyclic and negacyclic NTT profiles do not match".into(),
                                )
                            })?;
                            if nb.params() != params {
                                return Err(AkitaError::InvalidSetup(
                                    "cyclic and negacyclic NTT profiles do not match".into(),
                                ));
                            }
                            match nb.negacyclic() {
                                Some(neg) => neg,
                                None if n_a == 0 => &[],
                                None => {
                                    return Err(AkitaError::InvalidSetup(
                                        "negacyclic NTT domain not prepared".into(),
                                    ));
                                }
                            }
                        }
                        None if n_a == 0 => &[],
                        None => {
                            return Err(AkitaError::InvalidSetup(
                                "negacyclic NTT domain not prepared".into(),
                            ));
                        }
                    };
                    let plan = plan_fused_quotients::<F, _, _, D>(
                        t_hat,
                        z_folded_rings,
                        n_b,
                        n_a,
                        z_folded_max_abs,
                        t_digit_abs_bound,
                        params,
                    )?;
                    return fused_split_eq_quotients_with_params(
                        FusedMatrixSource::Cached {
                            negacyclic: neg,
                            cyclic: cyc_base.cyclic,
                        },
                        t_hat,
                        z_folded_rings,
                        plan,
                        params,
                    );
                }
            }
        };
    }
    run_profile!(Q32, q32_base);
    run_profile!(Q64, q64_base);
    run_profile!(Q128, q128_base);
    Err(AkitaError::InvalidSetup(
        "cyclic and negacyclic NTT profiles do not match".into(),
    ))
}

pub(super) fn unpack_device_cyclic_rings<
    F: Field + CanonicalEncoding,
    const K: usize,
    const D: usize,
>(
    limbs: &[i32],
    expected_rings: usize,
    params: &CrtNttParamSet<i32, K, D>,
) -> Result<Vec<CyclotomicRing<F, D>>, AkitaError> {
    let stride = K
        .checked_mul(D)
        .ok_or_else(|| AkitaError::Internal("device cyclic output stride overflow".into()))?;
    let expected_len = expected_rings
        .checked_mul(stride)
        .ok_or_else(|| AkitaError::Internal("device cyclic output length overflow".into()))?;
    if limbs.len() != expected_len {
        return Err(AkitaError::Internal(format!(
            "device cyclic output length mismatch: expected {expected_len}, actual {}",
            limbs.len()
        )));
    }
    let mut out = Vec::with_capacity(expected_rings);
    for ring_limbs in limbs.chunks_exact(stride) {
        let mut crt = CyclotomicCrtNtt::<i32, K, D>::zero();
        for (k, dst) in crt.limbs.iter_mut().enumerate() {
            let src = &ring_limbs[k * D..(k + 1) * D];
            for (slot, &val) in dst.iter_mut().zip(src.iter()) {
                *slot = MontCoeff::from_raw(val);
            }
        }
        out.push(crt.to_ring_cyclic(params));
    }
    Ok(out)
}

pub(crate) struct MultiSliceBPlan<'a> {
    pub(crate) physical_n_b: usize,
    pub(crate) planes_per_claim: usize,
    pub(crate) geometry: &'a CommitmentSliceGeometry,
    pub(crate) log_basis_outer: u32,
}

pub(super) type CyclicMatrixLimbs<'a, const K: usize> = ([i32; K], [&'a [i32]; K], &'a [i32]);

pub(super) fn cyclic_matrix_limbs<'a, const K: usize, const D: usize>(
    base: &CyclicNttBaseView<'a, K, D>,
    num_rows: usize,
    width: usize,
) -> Option<CyclicMatrixLimbs<'a, K>> {
    let required = num_rows.checked_mul(width)?;
    if base.cyclic.len() < required {
        return None;
    }
    let primes = std::array::from_fn(|k| base.params.primes[k].p);
    let twiddles = std::array::from_fn(|k| {
        let pows = base.params.twiddles[k].fwd_cyclic_powers();
        // SAFETY: `MontCoeff<i32>` is `#[repr(transparent)]` over `i32`.
        unsafe { std::slice::from_raw_parts(pows.as_ptr().cast::<i32>(), pows.len()) }
    });
    let limb_count = required.checked_mul(K)?.checked_mul(D)?;
    // SAFETY: `CyclotomicCrtNtt<i32, K, D>` and `MontCoeff<i32>` are `#[repr(transparent)]`.
    let matrix_limbs =
        unsafe { std::slice::from_raw_parts(base.cyclic.as_ptr().cast::<i32>(), limb_count) };
    Some((primes, twiddles, matrix_limbs))
}

fn with_cyclic_matrix_view<const K: usize, const D: usize, R>(
    base: &CyclicNttBaseView<'_, K, D>,
    num_rows: usize,
    width: usize,
    f: impl FnOnce(&CyclicMatrixView<'_>) -> Option<R>,
) -> Option<R> {
    let backing_bytes = base.backing_bytes?;
    let (primes, twiddles, matrix_limbs) = cyclic_matrix_limbs(base, num_rows, width)?;
    f(&CyclicMatrixView {
        ring_d: D,
        num_primes: K,
        num_rows,
        width,
        primes: &primes,
        fwd_twiddles: &twiddles,
        matrix_limbs,
        matrix_backing_bytes: backing_bytes,
        matrix_device_cache: base.device_cache,
    })
}

macro_rules! dispatch_cyclic_device {
    ($slot:expr, $call:ident, $($arg:expr),+) => {{
        let slot = $slot.into();
        if const { crt_profile_selectable::<F>(CrtNttProfile::Q32) } {
            if let Some(cyc) = slot.q32_base() {
                return $call::<F, _, D>(&cyc, $($arg),+);
            }
        }
        if const { crt_profile_selectable::<F>(CrtNttProfile::Q64) } {
            if let Some(cyc) = slot.q64_base() {
                return $call::<F, _, D>(&cyc, $($arg),+);
            }
        }
        if const { crt_profile_selectable::<F>(CrtNttProfile::Q128) } {
            if let Some(cyc) = slot.q128_base() {
                return $call::<F, _, D>(&cyc, $($arg),+);
            }
        }
        None
    }};
}

/// # Safety
/// When `z_backing_bytes` is supplied, it must describe initialized, immutable
/// page-aligned backing storage for `z_folded_rings` that stays live for the call.
unsafe fn try_device_centered_cyclic<
    F: Field + CanonicalEncoding,
    const K: usize,
    const D: usize,
>(
    base: &CyclicNttBaseView<'_, K, D>,
    num_rows: usize,
    z_folded_rings: &[[i32; D]],
    z_backing_bytes: Option<usize>,
    z_folded_max_abs: u32,
) -> Option<Result<Vec<CyclotomicRing<F, D>>, AkitaError>> {
    let device = CYCLIC_QUOTIENT_DEVICE.get()?;
    let width = z_folded_rings.len();
    if num_rows == 0 || width == 0 {
        return None;
    }
    let declared_bound = u64::from(z_folded_max_abs).max(1);
    let chunk_width = safe_crt_chunk_width::<F, i32, K, D>(base.params, width, declared_bound)?;
    if chunk_width < width
        || base
            .params
            .primes
            .iter()
            .any(|p| declared_bound >= p.p as u64)
    {
        return None;
    }
    let result = with_cyclic_matrix_view(base, num_rows, width, |view| {
        // SAFETY: the matrix view borrows its PageAlignedBuffer, which destroys the
        // cached value before mutating or freeing the pages. The caller vouches for Z's extent.
        unsafe {
            device.centered_i32_cyclic(
                view,
                z_folded_rings.as_flattened(),
                z_backing_bytes,
                declared_bound,
            )
        }
    })?;
    Some(
        result
            .and_then(|limbs| unpack_device_cyclic_rings::<F, K, D>(&limbs, num_rows, base.params)),
    )
}

/// # Safety
/// When `t_hat_backing_bytes` is supplied, it must describe initialized, immutable
/// page-aligned backing storage for `t_hat_planes` that stays live for the call.
unsafe fn try_device_multi_slice_i8_cyclic<
    F: Field + CanonicalEncoding,
    const K: usize,
    const D: usize,
>(
    base: &CyclicNttBaseView<'_, K, D>,
    t_hat_planes: &[[i8; D]],
    t_hat_backing_bytes: Option<usize>,
    plan: &MultiSliceBPlan<'_>,
) -> Option<Result<Vec<CyclotomicRing<F, D>>, AkitaError>> {
    let device = CYCLIC_QUOTIENT_DEVICE.get()?;
    let n_b = plan.physical_n_b;
    let geometry = plan.geometry;
    let total_rows = geometry.slice_count().get().checked_mul(n_b)?;
    let width = geometry.physical_input_width();
    if total_rows == 0 || width == 0 {
        return None;
    }
    let per_block = geometry.ring_elements_per_block_per_polynomial();
    let max_blocks = geometry.max_blocks_per_slice();
    let stride_per_poly = max_blocks.checked_mul(per_block).filter(|&s| s > 0)?;
    let num_polys = width / stride_per_poly;
    if num_polys == 0 || num_polys * stride_per_poly != width {
        return None;
    }
    let num_live_blocks = geometry.block_ranges().last().map(|r| r.end)?;
    if plan.planes_per_claim != num_live_blocks.checked_mul(per_block)?
        || t_hat_planes.len() != num_polys.saturating_mul(plan.planes_per_claim)
    {
        return None;
    }
    let digit_bound = match fused_quotient_digit_bound(plan.log_basis_outer) {
        Ok(bound) => bound,
        Err(error) => return Some(Err(error)),
    };
    if safe_crt_chunk_width::<F, i32, K, D>(base.params, width, digit_bound)? < width {
        return None;
    }
    let slice_ranges: Vec<(usize, usize)> = geometry
        .block_ranges()
        .iter()
        .map(|r| (r.start, r.end))
        .collect();
    let input = MultiSliceCyclicInput {
        t_hat_flat: t_hat_planes.as_flattened(),
        t_hat_backing_bytes,
        planes_per_claim: plan.planes_per_claim,
        per_block,
        max_blocks,
        slice_block_ranges: &slice_ranges,
        digit_bound,
    };
    let result = with_cyclic_matrix_view(base, n_b, width, |view| {
        // SAFETY: the matrix view borrows its PageAlignedBuffer, which destroys the
        // cached value before mutating or freeing the pages. The caller vouches for the digit extent.
        unsafe { device.multi_slice_i8_cyclic(view, &input) }
    })?;
    Some(
        result.and_then(|limbs| {
            unpack_device_cyclic_rings::<F, K, D>(&limbs, total_rows, base.params)
        }),
    )
}

/// # Safety
/// The optional Z backing extent must satisfy [`try_device_centered_cyclic`].
unsafe fn centered_cyclic_rows_with_base<
    F: Field + CanonicalEncoding,
    const K: usize,
    const D: usize,
>(
    base: &CyclicNttBaseView<'_, K, D>,
    num_rows: usize,
    z_folded_rings: &[[i32; D]],
    z_backing_bytes: Option<usize>,
    z_folded_max_abs: u32,
) -> Option<Result<Vec<CyclotomicRing<F, D>>, AkitaError>> {
    // SAFETY: the caller guarantees the optional Z backing extent.
    if let Some(res) = unsafe {
        try_device_centered_cyclic::<F, K, D>(
            base,
            num_rows,
            z_folded_rings,
            z_backing_bytes,
            z_folded_max_abs,
        )
    } {
        return Some(res);
    }
    let width = z_folded_rings.len();
    if num_rows == 0 || width == 0 {
        return Some(Ok(vec![CyclotomicRing::<F, D>::zero(); num_rows]));
    }
    let required = num_rows.checked_mul(width)?;
    if base.cyclic.len() < required {
        return None;
    }
    let actual_bound = centered_rows_abs_bound(z_folded_rings, width);
    if actual_bound == 0 {
        return Some(Ok(vec![CyclotomicRing::<F, D>::zero(); num_rows]));
    }
    let capacity_bound = u64::from(z_folded_max_abs).max(actual_bound);
    let chunk_width = safe_crt_chunk_width::<F, i32, K, D>(base.params, width, capacity_bound)?;
    let lut = (actual_bound <= u64::from(CENTERED_LUT_MAX_ABS))
        .then(|| CenteredMontLut::<i32, K>::new(base.params, actual_bound as i32));
    let dot_batch = base.params.pointwise_dot_batch_size();
    let num_chunks = width.div_ceil(chunk_width);
    let tiles_per_chunk = MIN_FUSED_TILES.div_ceil(num_chunks).max(1);
    let base_tile_width = (FUSED_L2_CACHE_BYTES / (K * D * size_of::<i32>())).max(1);
    let mut rows = vec![CyclotomicRing::<F, D>::zero(); num_rows];
    for chunk_idx in 0..num_chunks {
        let chunk = FusedQuotientPlan::chunk_range(width, chunk_width, chunk_idx);
        let tile_width = base_tile_width.min(chunk.len().div_ceil(tiles_per_chunk).max(1));
        let num_tiles = chunk.len().div_ceil(tile_width);
        let accs = cfg_fold_reduce!(
            0..num_tiles,
            || vec![CyclotomicCrtNtt::<i32, K, D>::zero(); num_rows],
            |mut accs: Vec<CyclotomicCrtNtt<i32, K, D>>, tile_idx| {
                let tile_start = chunk.start + tile_idx * tile_width;
                let tile_end = (tile_start + tile_width).min(chunk.end);
                let mut rhs_buf = vec![CyclotomicCrtNtt::<i32, K, D>::zero(); dot_batch];
                let mut col = tile_start;
                while col < tile_end {
                    let run_end = (col + dot_batch).min(tile_end);
                    let run_len = run_end - col;
                    for (offset, (slot, z_row)) in rhs_buf[..run_len]
                        .iter_mut()
                        .zip(&z_folded_rings[col..run_end])
                        .enumerate()
                    {
                        for row in 0..num_rows {
                            base.cyclic[row * width + col + offset].prefetch();
                        }
                        // SAFETY: `lut` was built with `actual_bound >= max |z_row|`.
                        unsafe {
                            slot.assign_centered_i32_cyclic(z_row, base.params, lut.as_ref())
                        };
                    }
                    for (row, acc) in accs.iter_mut().enumerate() {
                        let row_base = row * width + col;
                        acc.add_assign_pointwise_dot(
                            &base.cyclic[row_base..row_base + run_len],
                            &rhs_buf[..run_len],
                            base.params,
                        );
                    }
                    col = run_end;
                }
                accs
            },
            |mut left: Vec<CyclotomicCrtNtt<i32, K, D>>,
             right: Vec<CyclotomicCrtNtt<i32, K, D>>| {
                for (dst, src) in left.iter_mut().zip(&right) {
                    add_ntt_into(dst, src, base.params);
                }
                left
            }
        );
        for (dst, acc) in rows.iter_mut().zip(&accs) {
            *dst += acc.to_ring_cyclic::<F>(base.params);
        }
    }
    Some(Ok(rows))
}

/// # Safety
/// The optional Z backing extent must satisfy [`try_device_centered_cyclic`].
pub(crate) unsafe fn centered_cyclic_rows<'a, F: Field + CanonicalEncoding, const D: usize>(
    cyclic_slot: impl Into<CyclicNttSlot<'a, D>>,
    num_rows: usize,
    z_folded_rings: &[[i32; D]],
    z_backing_bytes: Option<usize>,
    z_folded_max_abs: u32,
) -> Option<Result<Vec<CyclotomicRing<F, D>>, AkitaError>> {
    // SAFETY: every CRT profile receives the same caller-validated Z backing extent.
    unsafe {
        dispatch_cyclic_device!(
            cyclic_slot,
            centered_cyclic_rows_with_base,
            num_rows,
            z_folded_rings,
            z_backing_bytes,
            z_folded_max_abs
        )
    }
}

/// # Safety
/// The optional digit backing extent must satisfy [`try_device_multi_slice_i8_cyclic`].
pub(crate) unsafe fn try_multi_slice_i8_cyclic_rows_device<
    'a,
    F: Field + CanonicalEncoding,
    const D: usize,
>(
    cyclic_slot: impl Into<CyclicNttSlot<'a, D>>,
    t_hat_planes: &[[i8; D]],
    t_hat_backing_bytes: Option<usize>,
    plan: &MultiSliceBPlan<'_>,
) -> Option<Result<Vec<CyclotomicRing<F, D>>, AkitaError>> {
    // SAFETY: every CRT profile receives the same caller-validated digit backing extent.
    unsafe {
        dispatch_cyclic_device!(
            cyclic_slot,
            try_device_multi_slice_i8_cyclic,
            t_hat_planes,
            t_hat_backing_bytes,
            plan
        )
    }
}

#[cfg(test)]
pub(super) fn fused_test_reduced_profile<F: Field + CanonicalEncoding, const D: usize>(
    flat: &[CyclotomicRing<F, D>],
    n_b: usize,
    n_a: usize,
    t_hat: &[[i8; D]],
    z: &[[i32; D]],
) -> (
    FusedQuotientRows<F, D>,
    FusedQuotientRows<F, D>,
    usize,
    usize,
) {
    use akita_algebra::ntt::tables::I16_TAIL_PRIME;
    let params = CrtNttParamSet::<i16, 1, D>::new([I16_TAIL_PRIME]);
    let plan = plan_fused_quotients::<F, _, _, D>(t_hat, z, n_b, n_a, 1, 1, &params)
        .expect("reduced CRT plan");
    let (neg, cyc): (Vec<_>, Vec<_>) = flat
        .iter()
        .map(|entry| CyclotomicCrtNtt::from_ring_pair_with_params(entry, &params))
        .unzip();
    let cached = fused_split_eq_quotients_with_params(
        FusedMatrixSource::Cached {
            negacyclic: &neg,
            cyclic: &cyc,
        },
        t_hat,
        z,
        plan,
        &params,
    )
    .expect("reduced cached route");
    let streamed = fused_split_eq_quotients_with_params(
        FusedMatrixSource::Field(flat),
        t_hat,
        z,
        plan,
        &params,
    )
    .expect("reduced streamed route");
    (
        cached,
        streamed,
        plan.t_chunk_width.expect("cyclic chunks"),
        plan.z_chunk_width.expect("paired chunks"),
    )
}
