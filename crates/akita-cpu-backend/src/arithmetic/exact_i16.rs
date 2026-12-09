use super::CpuPreparedSetup;
use crate::sources::block_digits::{DigitShape, I16Rows};
use akita_algebra::ntt::crt::CrtCapacity;
use akita_algebra::ntt::prime::I32_LAZY_DOT_BATCH;
use akita_algebra::ntt::tables::{Q32_MAX_RING_D, Q32_NUM_PRIMES, Q32_PRIMES};
use akita_algebra::{CrtNttParamSet, CyclotomicCrtNtt, CyclotomicRing, MontCoeff};
use akita_error::AkitaError;
use akita_params::balanced_signed_digit_abs_bound;
use akita_types::{AkitaExpandedSetup, AkitaSetupSeed, NttCacheKey, NttTransformDomain};
#[allow(unused_imports)]
use jolt_field::solinas::parallel::*;
use jolt_field::{CanonicalEncoding, Field};
use std::any::{Any, TypeId};
use std::ops::Range;
use std::sync::{Arc, Mutex, Weak};

const BLOCK_TILE: usize = 8;
// `20 * (p/2)^2 + 2^31 * p < i64::MAX` for `p < 2^30`.
const MAX_CENTERED_LAZY_PRODUCTS: usize = 20;
const MAX_TILED_LIMBS: usize = 8;
const MAX_TILED_CACHE_ENTRIES: usize = 2;

fn partition_groups(total: usize, num_groups: usize) -> Vec<Range<usize>> {
    let groups = num_groups.min(total).max(1);
    let base = total / groups;
    let rem = total % groups;
    let mut out = Vec::with_capacity(groups);
    let mut start = 0usize;
    for idx in 0..groups {
        let len = base + usize::from(idx < rem);
        out.push(start..start + len);
        start += len;
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TiledLimbSplit {
    count: usize,
    bits: u32,
}

impl TiledLimbSplit {
    fn fitting(
        modulus_bits: u32,
        capacity: &CrtCapacity,
        ring_dimension: usize,
        width: usize,
        rhs_abs_bound: u64,
    ) -> Option<Self> {
        (2..=MAX_TILED_LIMBS).find_map(|count| {
            let bits = (modulus_bits + 1).div_ceil(count as u32);
            (bits < 127
                && capacity.supports_modulus(width, ring_dimension, 1u128 << bits, rhs_abs_bound))
            .then_some(Self { count, bits })
        })
    }

    fn take_low_limb<const D: usize>(self, rest: &mut [i128; D], low: &mut [i128; D]) {
        let half = 1i128 << (self.bits - 1);
        let mask = (1i128 << self.bits) - 1;
        for (value, low) in rest.iter_mut().zip(low.iter_mut()) {
            let bits = *value & mask;
            let carry = i128::from(bits >= half);
            *low = bits - (carry << self.bits);
            *value = (*value >> self.bits) + carry;
        }
    }
}

struct PreparedTiledLimbMatrix<const D: usize> {
    params: CrtNttParamSet<i32, Q32_NUM_PRIMES, D>,
    split: TiledLimbSplit,
    num_pos: usize,
    pos_tile: usize,
    num_digits: usize,
    data: Vec<MontCoeff<i32>>,
}

impl<const D: usize> PreparedTiledLimbMatrix<D> {
    #[tracing::instrument(skip_all, name = "tiled_limb_matrix_build")]
    fn build<F: Field + CanonicalEncoding>(
        entries: &[CyclotomicRing<F, D>],
        num_pos: usize,
        num_digits: usize,
        split: TiledLimbSplit,
    ) -> Self {
        let params = CrtNttParamSet::<i32, Q32_NUM_PRIMES, D>::new(Q32_PRIMES);
        let pos_tile = (MAX_CENTERED_LAZY_PRODUCTS / num_digits).max(1);
        let num_pos_groups = num_pos.div_ceil(pos_tile);
        let cols_per_group = pos_tile * num_digits;
        let num_j_vecs = D / 4;
        let prime_stride = num_j_vecs * cols_per_group * split.count * 4;
        let group_stride = Q32_NUM_PRIMES * prime_stride;
        let mut data = vec![MontCoeff::from_raw(0i32); num_pos_groups * group_stride];

        let fill_group = |(pg, group_slice): (usize, &mut [MontCoeff<i32>])| {
            let pos_start = pg * pos_tile;
            let pos_end = (pos_start + pos_tile).min(num_pos);
            let mut low = [0i128; D];
            for pos in pos_start..pos_end {
                let p_in = pos - pos_start;
                let col0 = pos * num_digits;
                for d in 0..num_digits {
                    let col_in_group = p_in * num_digits + d;
                    let mut rest = entries[col0 + d].centered_coefficients_i128();
                    for limb in 0..split.count {
                        let value = if limb + 1 < split.count {
                            split.take_low_limb(&mut rest, &mut low);
                            &low
                        } else {
                            &rest
                        };
                        let ntt = CyclotomicCrtNtt::from_centered_coefficients(value, &params);
                        for k in 0..Q32_NUM_PRIMES {
                            let prime = params.primes[k];
                            let k_base = k * prime_stride;
                            let src = &ntt.limbs[k];
                            for j_vec in 0..num_j_vecs {
                                let dst_start = k_base
                                    + (j_vec * cols_per_group + col_in_group) * split.count * 4
                                    + limb * 4;
                                let src_start = j_vec * 4;
                                for lane in 0..4 {
                                    group_slice[dst_start + lane] = MontCoeff::from_raw(
                                        prime.center(src[src_start + lane].raw()),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        };

        cfg_chunks_mut!(data, group_stride)
            .enumerate()
            .for_each(fill_group);

        Self {
            params,
            split,
            num_pos,
            pos_tile,
            num_digits,
            data,
        }
    }
}

struct TiledLimbCacheEntry {
    owner_ptr: usize,
    is_alive: Box<dyn Fn() -> bool + Send + Sync>,
    setup_seed: AkitaSetupSeed,
    field_type: TypeId,
    ring_d: usize,
    row_width: usize,
    num_digits: usize,
    rhs_abs_bound: u64,
    /// Exact copy of the field prefix `[..row_width * D]` so warm reuse across
    /// distinct `AkitaExpandedSetup` instances verifies exact matrix equality.
    matrix_prefix: Arc<dyn Any + Send + Sync>,
    matrix: Arc<dyn Any + Send + Sync>,
}

static TILED_LIMB_CACHE: Mutex<Vec<TiledLimbCacheEntry>> = Mutex::new(Vec::new());

fn get_or_build_tiled_limb_matrix<F, const D: usize>(
    expanded: &Arc<AkitaExpandedSetup<F>>,
    row_width: usize,
    num_digits: usize,
    rhs_abs_bound: u64,
) -> Result<Option<Arc<PreparedTiledLimbMatrix<D>>>, AkitaError>
where
    F: Field + CanonicalEncoding,
{
    if D < 32
        || D > Q32_MAX_RING_D
        || num_digits == 0
        || num_digits > I32_LAZY_DOT_BATCH
        || !row_width.is_multiple_of(num_digits)
    {
        return Ok(None);
    }
    let Some(modulus) = (-F::one()).to_u128_checked().and_then(|v| v.checked_add(1)) else {
        return Ok(None);
    };
    let modulus_bits = u128::BITS - modulus.leading_zeros();
    let capacity = CrtCapacity::from_prime_moduli(Q32_PRIMES.map(|prime| prime.p as u128));
    let Some(split) = TiledLimbSplit::fitting(modulus_bits, &capacity, D, row_width, rhs_abs_bound)
    else {
        return Ok(None);
    };

    let owner_ptr = Arc::as_ptr(expanded) as usize;
    let setup_seed = &expanded.descriptor().setup_seed;
    let field_type = TypeId::of::<F>();
    let prefix_len = row_width.checked_mul(D).ok_or_else(|| {
        AkitaError::InvalidSetup("tiled limb matrix prefix length overflow".into())
    })?;
    let flat_prefix = expanded
        .shared_matrix()
        .as_field_slice()
        .get(..prefix_len)
        .ok_or_else(|| {
            AkitaError::InvalidSetup("shared matrix shorter than tiled limb prefix".into())
        })?;

    {
        let cache = match TILED_LIMB_CACHE.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        for entry in cache.iter() {
            if entry.field_type == field_type
                && entry.ring_d == D
                && entry.row_width == row_width
                && entry.num_digits == num_digits
                && entry.rhs_abs_bound == rhs_abs_bound
            {
                let same_owner = entry.owner_ptr == owner_ptr && (entry.is_alive)();
                let same_matrix = same_owner
                    || (&entry.setup_seed == setup_seed
                        && entry
                            .matrix_prefix
                            .downcast_ref::<Vec<F>>()
                            .is_some_and(|cached| cached.as_slice() == flat_prefix));
                if same_matrix {
                    if let Ok(matrix) = entry
                        .matrix
                        .clone()
                        .downcast::<PreparedTiledLimbMatrix<D>>()
                    {
                        return Ok(Some(matrix));
                    }
                }
            }
        }
    }

    let matrix_view = expanded.shared_matrix().ring_view::<D>(1, row_width)?;
    let num_pos = row_width / num_digits;
    let built = Arc::new(PreparedTiledLimbMatrix::<D>::build(
        matrix_view.as_slice(),
        num_pos,
        num_digits,
        split,
    ));

    let weak: Weak<AkitaExpandedSetup<F>> = Arc::downgrade(expanded);
    let mut cache = match TILED_LIMB_CACHE.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    while cache.len() >= MAX_TILED_CACHE_ENTRIES {
        let _ = cache.remove(0);
    }
    cache.push(TiledLimbCacheEntry {
        owner_ptr,
        is_alive: Box::new(move || weak.strong_count() > 0),
        setup_seed: setup_seed.clone(),
        field_type,
        ring_d: D,
        row_width,
        num_digits,
        rhs_abs_bound,
        matrix_prefix: Arc::new(flat_prefix.to_vec()),
        matrix: built.clone(),
    });
    Ok(Some(built))
}

fn commit_rows_i16_tiled_limbs<F, S, const D: usize>(
    matrix: &PreparedTiledLimbMatrix<D>,
    source: &S,
    block_ranges: &[Range<usize>],
    shape: DigitShape,
) -> Result<Vec<Vec<CyclotomicRing<F, D>>>, AkitaError>
where
    F: Field + CanonicalEncoding,
    S: I16Rows<D>,
{
    let num_digits = matrix.num_digits;
    let limb_count = matrix.split.count;
    let pos_tile = matrix.pos_tile;
    let cols_per_group = pos_tile * num_digits;
    let num_j_vecs = D / 4;
    let prime_stride = num_j_vecs * cols_per_group * limb_count * 4;
    let group_stride = Q32_NUM_PRIMES * prime_stride;
    let rhs_block_stride = num_j_vecs * cols_per_group * 4;

    let active_blocks: Vec<(usize, Range<usize>)> = block_ranges
        .iter()
        .enumerate()
        .filter(|(_, range)| !range.is_empty())
        .map(|(idx, range)| (idx, range.clone()))
        .collect();
    let mut out = vec![vec![CyclotomicRing::<F, D>::zero(); 1]; block_ranges.len()];
    if active_blocks.is_empty() {
        return Ok(out);
    }

    #[cfg(feature = "parallel")]
    let num_groups = rayon::current_num_threads().max(1);
    #[cfg(not(feature = "parallel"))]
    let num_groups = 1usize;
    let groups = partition_groups(active_blocks.len(), num_groups);
    let weights: Vec<F> = (1..limb_count)
        .map(|limb| F::pow2(matrix.split.bits as usize * limb))
        .collect();

    let run_group =
        |group_range: &Range<usize>| -> Result<Vec<(usize, CyclotomicRing<F, D>)>, AkitaError> {
            let group = &active_blocks[group_range.clone()];
            let group_len = group.len();
            let max_pos = group.iter().map(|(_, r)| r.len()).max().unwrap_or(0);
            if max_pos > matrix.num_pos {
                return Err(AkitaError::InvalidSize {
                    expected: matrix.num_pos * num_digits,
                    actual: max_pos * num_digits,
                });
            }
            let num_pos_groups = max_pos.div_ceil(pos_tile);

            // Accumulators indexed as `((k * group_len + b) * limb_count + limb) * D`
            // so each block's `limb_count` limbs sit contiguously for the fused
            // multi-limb packed dot kernel.
            let acc_block_stride = limb_count * D;
            let mut acc_buf =
                vec![MontCoeff::from_raw(0i32); Q32_NUM_PRIMES * group_len * acc_block_stride];
            // Single-ring digit scratch (`10 KiB` at `D = 1024, num_digits = 5`)
            // stays resident in L1D across both primes `k = 0, 1`.
            let mut ring_digits = vec![[0i16; D]; num_digits];
            // Packed `[k][bi][j_vec][m][4]` RHS tile (`1.28 MiB` per thread at
            // `BLOCK_TILE = 8, D = 1024, cols_per_group = 20`).
            let mut rhs_tile =
                vec![MontCoeff::from_raw(0i32); Q32_NUM_PRIMES * BLOCK_TILE * rhs_block_stride];
            let mut active_in_pg: Vec<(usize, usize)> = Vec::with_capacity(group_len);
            let rhs_vec_stride = cols_per_group * 4;

            for pg in 0..num_pos_groups {
                let pos_start = pg * pos_tile;
                let pos_end = (pos_start + pos_tile).min(max_pos);
                let pg_len = pos_end - pos_start;
                active_in_pg.clear();

                for (b, (_, range)) in group.iter().enumerate() {
                    let avail = range.len().saturating_sub(pos_start).min(pg_len);
                    if avail > 0 {
                        active_in_pg.push((b, avail));
                    }
                }

                let pg_base = pg * group_stride;
                for chunk in active_in_pg.chunks(BLOCK_TILE) {
                    for (bi, &(b, avail)) in chunk.iter().enumerate() {
                        let ring_base = group[b].1.start + pos_start;
                        for p_in in 0..avail {
                            source.decompose_ring_i16_into(
                                ring_base + p_in,
                                shape,
                                &mut ring_digits,
                            )?;
                            let m_base = p_in * num_digits;
                            for k in 0..Q32_NUM_PRIMES {
                                let rhs_dst =
                                    &mut rhs_tile[(k * BLOCK_TILE + bi) * rhs_block_stride..];
                                for (d, digits) in ring_digits.iter().enumerate() {
                                    let m = m_base + d;
                                    // SAFETY: `rhs_dst` holds `num_j_vecs * cols_per_group * 4`
                                    // elements and `m < cols_per_group`, so
                                    // `rhs_dst[m * 4 + j_vec * rhs_vec_stride .. +4]` is in-bounds
                                    // for every `j_vec in 0..D/4`.
                                    unsafe {
                                        CyclotomicCrtNtt::forward_ntt_centered_i16_limb_centered_packed(
                                            rhs_dst.as_mut_ptr().add(m * 4),
                                            rhs_vec_stride,
                                            digits,
                                            k,
                                            &matrix.params,
                                        );
                                    }
                                }
                            }
                        }
                    }

                    let first_avail = chunk[0].1;
                    let uniform = chunk.iter().all(|&(_, a)| a == first_avail);

                    for k in 0..Q32_NUM_PRIMES {
                        let lhs_base = matrix.data[pg_base + k * prime_stride..].as_ptr();
                        let acc_prime_ptr =
                            acc_buf[k * group_len * acc_block_stride..].as_mut_ptr();
                        let mut rhs_bases = [std::ptr::null::<MontCoeff<i32>>(); BLOCK_TILE];
                        for bi in 0..chunk.len() {
                            rhs_bases[bi] =
                                rhs_tile[(k * BLOCK_TILE + bi) * rhs_block_stride..].as_ptr();
                        }

                        let run_blocks = |accs: &[*mut MontCoeff<i32>],
                                          rhss: &[*const MontCoeff<i32>],
                                          avail: usize| {
                            // SAFETY: `lhs_base` and `rhss` hold `avail * num_digits <= 20`
                            // centered packed vectors, and `accs` are mutually disjoint.
                            unsafe {
                                CyclotomicCrtNtt::pointwise_dot_acc_limb_packed_blocks(
                                    accs,
                                    lhs_base,
                                    rhss,
                                    avail * num_digits,
                                    cols_per_group,
                                    limb_count,
                                    k,
                                    &matrix.params,
                                );
                            }
                        };
                        if uniform {
                            let mut acc_ptrs = [std::ptr::null_mut::<MontCoeff<i32>>(); BLOCK_TILE];
                            for (bi, &(b, _)) in chunk.iter().enumerate() {
                                // SAFETY: `b < group_len` and indices in `chunk` are strictly increasing.
                                acc_ptrs[bi] = unsafe { acc_prime_ptr.add(b * acc_block_stride) };
                            }
                            run_blocks(
                                &acc_ptrs[..chunk.len()],
                                &rhs_bases[..chunk.len()],
                                first_avail,
                            );
                        } else {
                            for (bi, &(b, avail)) in chunk.iter().enumerate() {
                                // SAFETY: `b < group_len`.
                                let acc_ptr = unsafe { acc_prime_ptr.add(b * acc_block_stride) };
                                run_blocks(&[acc_ptr], &[rhs_bases[bi]], avail);
                            }
                        }
                    }
                }
            }

            let mut acc_ntt = CyclotomicCrtNtt::<i32, Q32_NUM_PRIMES, D>::zero();
            Ok(group
                .iter()
                .enumerate()
                .map(|(b, &(orig_idx, _))| {
                    let mut row = CyclotomicRing::<F, D>::zero();
                    for limb in 0..limb_count {
                        for k in 0..Q32_NUM_PRIMES {
                            let src_start = ((k * group_len + b) * limb_count + limb) * D;
                            acc_ntt.limbs[k].copy_from_slice(&acc_buf[src_start..src_start + D]);
                        }
                        let limb_ring = acc_ntt.to_ring::<F>(&matrix.params);
                        if limb == 0 {
                            row = limb_ring;
                        } else {
                            limb_ring.scale_accumulate_into(&mut row, weights[limb - 1]);
                        }
                    }
                    (orig_idx, row)
                })
                .collect())
        };

    let group_results: Vec<Vec<(usize, CyclotomicRing<F, D>)>> =
        cfg_iter!(groups).map(run_group).collect::<Result<_, _>>()?;

    for group in group_results {
        for (orig_idx, ring) in group {
            out[orig_idx][0] = ring;
        }
    }
    Ok(out)
}

#[tracing::instrument(skip_all, name = "dense_commit_rows_exact_i16")]
pub(super) fn commit_rows_i16<F, S, const D: usize>(
    prepared: &CpuPreparedSetup<F>,
    n_a: usize,
    row_width: usize,
    source: &S,
    block_ranges: &[Range<usize>],
    shape: DigitShape,
) -> Result<Vec<Vec<CyclotomicRing<F, D>>>, AkitaError>
where
    F: Field + CanonicalEncoding,
    S: I16Rows<D>,
{
    let rhs_abs_bound = balanced_signed_digit_abs_bound(shape.log_basis)
        .ok_or_else(|| AkitaError::InvalidSetup("invalid signed digit basis".into()))?;

    if n_a == 1 && source.guarantees_balanced_i16_digits(shape) {
        if let Some(matrix) = get_or_build_tiled_limb_matrix::<F, D>(
            &prepared.expanded,
            row_width,
            shape.num_digits,
            rhs_abs_bound,
        )? {
            if matrix.params.pointwise_dot_batch_size() >= shape.num_digits
                && matrix.params.pointwise_dot_batch_size() > 1
            {
                return commit_rows_i16_tiled_limbs(&matrix, source, block_ranges, shape);
            }
        }
    }

    prepared.with_shared_ntt::<D, _>(
        NttCacheKey::from_matrix_shape(
            D,
            n_a,
            row_width,
            NttTransformDomain::ExactNegacyclicI16 {
                width: row_width,
                rhs_abs_bound,
            },
        )?,
        |ntt| {
            let fill = |scratch: &mut Option<S::I16Scratch>, rings: &Range<usize>| {
                if rings.is_empty() {
                    return Ok(vec![CyclotomicRing::zero(); n_a]);
                }
                let scratch = scratch
                    .get_or_insert_with(|| source.i16_scratch(shape, row_width / shape.num_digits));
                let rhs = source.i16_rows(rings.clone(), shape, scratch)?;
                ntt.mat_vec_i16::<F>(shape.log_basis, n_a, rhs)
            };
            #[cfg(feature = "parallel")]
            {
                cfg_iter!(block_ranges).map_init(|| None, fill).collect()
            }
            #[cfg(not(feature = "parallel"))]
            {
                let mut rhs = None;
                block_ranges
                    .iter()
                    .map(|rings| fill(&mut rhs, rings))
                    .collect()
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sources::block_digits::LiveRings;
    use crate::sources::poly_helpers::SignedDigitBasis;
    use akita_algebra::ring::cyclotomic::BalancedDecomposePow2Params;
    use akita_algebra::Ring;
    use akita_params::FlatMatrix;
    use akita_types::AkitaSetupDescriptor;
    use jolt_field::{Prime128Offset6A23801F, Prime32Offset99, Prime64Offset59};

    fn assert_tiled_matches_reference<F: Field + CanonicalEncoding, const D: usize>(
        block_ranges: &[Range<usize>],
        max_pos: usize,
        num_digits: usize,
        log_basis: u32,
    ) {
        let row_width = max_pos * num_digits;
        let rhs_abs_bound = balanced_signed_digit_abs_bound(log_basis).unwrap();
        let q = (-F::one()).to_u128_checked().unwrap() + 1;
        let (half_q, digit_bound) = ((q - 1) / 2, 1i128 << (log_basis - 1));
        let matrix_elems: Vec<CyclotomicRing<F, D>> = (0..row_width)
            .map(|col| {
                CyclotomicRing::from_coefficients(std::array::from_fn(|j| match (col + j) % 5 {
                    0 => F::from_u128_reduced(half_q),
                    1 => -F::from_u128_reduced(half_q),
                    2 => F::from_u128_reduced(half_q.saturating_sub(1)),
                    3 => -F::from_u128_reduced(half_q.saturating_sub(1)),
                    _ => {
                        let lo = (col as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            ^ (j as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        let hi = (col as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
                        F::from_u128_reduced(((u128::from(hi) << 64) | u128::from(lo)) % q)
                    }
                }))
            })
            .collect();
        let total_rings = block_ranges.iter().map(|r| r.end).max().unwrap_or(0).max(1);
        let coeffs: Vec<CyclotomicRing<F, D>> = (0..total_rings)
            .map(|r| {
                CyclotomicRing::from_coefficients(std::array::from_fn(|j| {
                    let idx = r * D + j;
                    match idx % 8 {
                        0 => F::from_u128_reduced(half_q),
                        1 => -F::from_u128_reduced(half_q),
                        2 => F::from_i128(digit_bound),
                        3 => F::from_i128(-digit_bound),
                        4 => F::from_i128(digit_bound - 1),
                        5 => F::from_i128(-(digit_bound - 1)),
                        6 => F::from_i128(0),
                        _ => {
                            let v = F::from_u64((idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
                            if (idx & 8) == 0 {
                                -v
                            } else {
                                v
                            }
                        }
                    }
                }))
            })
            .collect();
        let shape = DigitShape {
            num_digits,
            log_basis,
        };
        let params = BalancedDecomposePow2Params::<F>::new(num_digits, log_basis);
        let source = LiveRings {
            coeffs: &coeffs,
            params: &params,
            basis: SignedDigitBasis::new(log_basis).unwrap(),
        };
        let capacity = CrtCapacity::from_prime_moduli(Q32_PRIMES.map(|p| p.p as u128));
        let split = TiledLimbSplit::fitting(
            u128::BITS - q.leading_zeros(),
            &capacity,
            D,
            row_width,
            rhs_abs_bound,
        )
        .unwrap();
        let tiled_matrix =
            PreparedTiledLimbMatrix::<D>::build(&matrix_elems, max_pos, num_digits, split);
        let tiled =
            commit_rows_i16_tiled_limbs::<F, _, D>(&tiled_matrix, &source, block_ranges, shape)
                .unwrap();

        let mut scratch = source.i16_scratch(shape, max_pos);
        let reference: Vec<Vec<CyclotomicRing<F, D>>> = block_ranges
            .iter()
            .map(|rings| {
                if rings.is_empty() {
                    return vec![CyclotomicRing::zero()];
                }
                let rhs = source.i16_rows(rings.clone(), shape, &mut scratch).unwrap();
                vec![matrix_elems
                    .iter()
                    .zip(rhs)
                    .fold(CyclotomicRing::zero(), |acc, (a, d)| {
                        acc + (*a * CyclotomicRing::from_coefficients(d.map(F::from_i16)))
                    })]
            })
            .collect();
        assert_eq!(tiled, reference);
    }

    #[test]
    fn tiled_commit_rows_i16_matches_reference_worst_case_shapes_and_fields() {
        let r9 = [
            0..9,
            9..18,
            18..18,
            18..27,
            27..36,
            36..45,
            45..54,
            54..61,
            61..61,
        ];
        assert_tiled_matches_reference::<Prime128Offset6A23801F, 64>(&r9, 9, 5, 14);
        assert_tiled_matches_reference::<Prime128Offset6A23801F, 1024>(
            &[0..6, 6..12, 12..16, 16..16, 16..22, 22..25],
            6,
            5,
            14,
        );
        for num_digits in 1..=6 {
            assert_tiled_matches_reference::<Prime128Offset6A23801F, 32>(
                &[0..5, 5..10, 10..10, 10..14, 14..17],
                5,
                num_digits,
                14,
            );
        }
        assert_tiled_matches_reference::<Prime128Offset6A23801F, 32>(
            &[0..4, 4..8, 8..11],
            4,
            4,
            16,
        );
        assert_tiled_matches_reference::<Prime64Offset59, 32>(&[0..5, 5..9, 9..9, 9..13], 5, 5, 14);
        assert_tiled_matches_reference::<Prime32Offset99, 32>(&[0..5, 5..9, 9..12], 5, 3, 14);
    }

    #[test]
    fn tiled_limb_cache_keys_eviction_and_capacity_refusal() {
        type F = Prime128Offset6A23801F;
        fn make_setup<const D: usize>(
            seed_byte: u8,
            row_width: usize,
            offset: u64,
        ) -> Arc<AkitaExpandedSetup<F>> {
            let elems: Vec<CyclotomicRing<F, D>> = (0..row_width)
                .map(|c| {
                    CyclotomicRing::from_coefficients(std::array::from_fn(|j| {
                        F::from_u64(c as u64 * 31 + j as u64 + offset)
                    }))
                })
                .collect();
            Arc::new(AkitaExpandedSetup {
                descriptor: AkitaSetupDescriptor {
                    max_num_vars: 12,
                    max_num_batched_polys: 1,
                    num_field_elements: row_width * D,
                    setup_seed: AkitaSetupSeed::from([seed_byte; 32]),
                },
                shared_matrix: FlatMatrix::from_ring_slice(&elems),
            })
        }
        let (w, num_digits, b) = (
            15usize,
            5usize,
            balanced_signed_digit_abs_bound(14).unwrap(),
        );
        let get = |s: &Arc<AkitaExpandedSetup<F>>, w, num_digits, b| {
            get_or_build_tiled_limb_matrix::<F, 32>(s, w, num_digits, b).unwrap()
        };

        let s1 = make_setup::<32>(11, w, 1);
        let m1 = get(&s1, w, num_digits, b).unwrap();
        assert!(Arc::ptr_eq(&m1, &get(&s1, w, num_digits, b).unwrap()));
        assert!(Arc::ptr_eq(
            &m1,
            &get(&make_setup::<32>(11, w, 1), w, num_digits, b).unwrap()
        ));
        assert!(!Arc::ptr_eq(
            &m1,
            &get(&make_setup::<32>(11, w, 999), w, num_digits, b).unwrap()
        ));

        let m2 = get(&make_setup::<32>(22, w, 2), w, num_digits, b).unwrap();
        let _m3 = get(&make_setup::<32>(33, w, 3), w, num_digits, b).unwrap();
        let m1_rebuilt = get(&s1, w, num_digits, b).unwrap();
        assert!(!Arc::ptr_eq(&m1, &m1_rebuilt) && !Arc::ptr_eq(&m2, &m1_rebuilt));

        assert!(get_or_build_tiled_limb_matrix::<F, 16>(
            &make_setup::<16>(44, w, 1),
            w,
            num_digits,
            b
        )
        .unwrap()
        .is_none());
        for (cw, cnd, cb) in [(w, 0, b), (w, 7, b), (14, 5, b), (w, num_digits, u64::MAX)] {
            assert!(get(&s1, cw, cnd, cb).is_none());
        }
    }
}
