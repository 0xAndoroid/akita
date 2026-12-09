use super::round_accumulation::{
    sum_acc_array, DirectAcc, ExactAcc, PairSumAcc, MIN_PARALLEL_PAIR_WORK,
};
use crate::opaque::sumcheck::{assume_initialized_fold_output, uninitialized_fold_output};
use akita_error::AkitaError;
use jolt_field::{solinas::parallel::*, Field, Unreduced};
use std::mem::MaybeUninit;

const EXACT_PREFIX_SEQUENTIAL_LEN: usize = 1 << 10;

/// Explicit prefix of a power-of-two table followed by one implicit default value.
pub(crate) struct ExactPrefixTable<T: Copy> {
    domain_len: usize,
    explicit: Vec<T>,
    default: T,
}

/// Checked shape for materializing a prefix without validating round-produced values.
#[derive(Clone, Copy)]
pub(super) struct ExactPrefixLayout {
    domain_len: usize,
    explicit_len: usize,
}

#[inline(always)]
fn accumulate_uninit_chunk_with<T: Copy, E: Field + Unreduced, A: PairSumAcc<E>, const N: usize>(
    outer: &mut [A; N],
    chunk_info: (usize, &mut [MaybeUninit<T>], usize),
    eq: (&[E], &[E]),
    default: T,
    produce_pair: &impl Fn(usize, bool) -> (T, Option<T>),
    pair_terms: &impl Fn(T, T, E) -> ([E; N], [E; N]),
) {
    let (second_index, chunk, pair_count) = chunk_info;
    let (first, second) = eq;
    let block_start = second_index * first.len();
    let block_end = pair_count.min(block_start + first.len());
    let mut inner = [A::zero(); N];
    for pair_index in block_start..block_end {
        let local = pair_index - block_start;
        let has_right = 2 * local + 1 < chunk.len();
        let (left, right_opt) = produce_pair(pair_index, has_right);
        chunk[2 * local].write(left);
        let right = match right_opt {
            Some(r) => {
                chunk[2 * local + 1].write(r);
                r
            }
            None => default,
        };
        let (factors, weighted) = pair_terms(left, right, first[local]);
        for ((dst, factor), w) in inner.iter_mut().zip(factors).zip(weighted) {
            dst.add_mul(factor, w);
        }
    }
    let second_weight = second[second_index];
    for (dst, acc) in outer.iter_mut().zip(inner) {
        dst.add_mul(second_weight, acc.reduce());
    }
}

fn fill_uninit_and_accumulate_with<
    T: Copy + Send + Sync,
    E: Field + Unreduced,
    A: PairSumAcc<E>,
    const N: usize,
>(
    explicit: &mut [MaybeUninit<T>],
    pair_count: usize,
    eq: (&[E], &[E]),
    default: T,
    produce_pair: impl Fn(usize, bool) -> (T, Option<T>) + Sync,
    pair_terms: impl Fn(T, T, E) -> ([E; N], [E; N]) + Sync,
) -> [E; N] {
    let first_len = eq.0.len();
    let block_count = pair_count.div_ceil(first_len);
    let min_blocks = (MIN_PARALLEL_PAIR_WORK / 2)
        .div_ceil(first_len.max(1))
        .max(1);
    let run_serial = !cfg!(feature = "parallel")
        || pair_count < MIN_PARALLEL_PAIR_WORK
        || block_count < 2 * min_blocks;
    let chunk_elems = 2 * first_len;
    #[cfg(feature = "parallel")]
    if !run_serial {
        return explicit
            .par_chunks_mut(chunk_elems)
            .enumerate()
            .with_min_len(min_blocks)
            .fold(
                || [A::zero(); N],
                |mut outer, (second_index, chunk)| {
                    accumulate_uninit_chunk_with(
                        &mut outer,
                        (second_index, chunk, pair_count),
                        eq,
                        default,
                        &produce_pair,
                        &pair_terms,
                    );
                    outer
                },
            )
            .reduce(|| [A::zero(); N], sum_acc_array)
            .map(A::reduce);
    }
    let _ = (run_serial, min_blocks);
    let mut outer = [A::zero(); N];
    for (second_index, chunk) in explicit.chunks_mut(chunk_elems).enumerate() {
        accumulate_uninit_chunk_with(
            &mut outer,
            (second_index, chunk, pair_count),
            eq,
            default,
            &produce_pair,
            &pair_terms,
        );
    }
    outer.map(A::reduce)
}

fn fill_uninit_and_accumulate<T: Copy + Send + Sync, E: Field + Unreduced, const N: usize>(
    explicit: &mut [MaybeUninit<T>],
    pair_count: usize,
    eq: (&[E], &[E]),
    default: T,
    produce_pair: impl Fn(usize, bool) -> (T, Option<T>) + Sync,
    pair_terms: impl Fn(T, T, E) -> ([E; N], [E; N]) + Sync,
) -> [E; N] {
    if E::SUM_IS_EXACT {
        fill_uninit_and_accumulate_with::<T, E, ExactAcc<E>, N>(
            explicit,
            pair_count,
            eq,
            default,
            produce_pair,
            pair_terms,
        )
    } else {
        fill_uninit_and_accumulate_with::<T, E, DirectAcc<E>, N>(
            explicit,
            pair_count,
            eq,
            default,
            produce_pair,
            pair_terms,
        )
    }
}

fn fold_serial_in_place_with<T: Copy, E: Field + Unreduced, A: PairSumAcc<E>, const N: usize>(
    explicit: &mut [T],
    lengths: (usize, usize),
    defaults: (T, T),
    eq: (&[E], &[E]),
    fold_pair: &impl Fn(T, T) -> T,
    pair_terms: &impl Fn(T, T, E) -> ([E; N], [E; N]),
) -> [E; N] {
    let (next_explicit_len, next_pair_count) = lengths;
    let (default, next_default) = defaults;
    let (first, second) = eq;
    let block_count = next_pair_count.div_ceil(first.len());
    let mut outer = [A::zero(); N];
    for (second_index, &second_weight) in second.iter().enumerate().take(block_count) {
        let block_start = second_index * first.len();
        let block_end = next_pair_count.min(block_start + first.len());
        let mut inner = [A::zero(); N];
        for pair_index in block_start..block_end {
            let s = 4 * pair_index;
            let left = fold_pair(explicit[s], explicit.get(s + 1).copied().unwrap_or(default));
            let right = if 2 * pair_index + 1 < next_explicit_len {
                let r = fold_pair(
                    explicit[s + 2],
                    explicit.get(s + 3).copied().unwrap_or(default),
                );
                explicit[2 * pair_index] = left;
                explicit[2 * pair_index + 1] = r;
                r
            } else {
                explicit[2 * pair_index] = left;
                next_default
            };
            let (factors, weighted) = pair_terms(left, right, first[pair_index - block_start]);
            for ((dst, factor), w) in inner.iter_mut().zip(factors).zip(weighted) {
                dst.add_mul(factor, w);
            }
        }
        for (dst, acc) in outer.iter_mut().zip(inner) {
            dst.add_mul(second_weight, acc.reduce());
        }
    }
    outer.map(A::reduce)
}

impl ExactPrefixLayout {
    pub(super) fn new(domain_len: usize, explicit_len: usize) -> Result<Self, AkitaError> {
        if domain_len == 0 || !domain_len.is_power_of_two() {
            return Err(AkitaError::Internal(format!(
                "exact-prefix domain length must be a nonzero power of two; got {domain_len}"
            )));
        }
        if explicit_len > domain_len {
            return Err(AkitaError::Internal(format!(
                "exact-prefix explicit table length: expected {domain_len}, actual {explicit_len}"
            )));
        }
        Ok(Self {
            domain_len,
            explicit_len,
        })
    }

    /// The checked range determines the length of the generated table.
    pub(super) fn materialize<T: Copy + Send + Sync>(
        self,
        value_at: impl Fn(usize) -> T + Sync + Send,
        default: T,
    ) -> ExactPrefixTable<T> {
        let explicit = if self.explicit_len < EXACT_PREFIX_SEQUENTIAL_LEN {
            (0..self.explicit_len).map(value_at).collect()
        } else {
            #[cfg(feature = "parallel")]
            {
                (0..self.explicit_len)
                    .into_par_iter()
                    .with_min_len(EXACT_PREFIX_SEQUENTIAL_LEN / 2)
                    .map(value_at)
                    .collect()
            }
            #[cfg(not(feature = "parallel"))]
            {
                (0..self.explicit_len).map(value_at).collect()
            }
        };
        ExactPrefixTable {
            domain_len: self.domain_len,
            explicit,
            default,
        }
    }

    /// Materializes the prefix and accumulates the first materialized round's
    /// split-equality pair terms in a single memory pass.
    pub(super) fn materialize_and_accumulate_pair_terms<T, E, const N: usize>(
        self,
        value_at: impl Fn(usize) -> T + Sync,
        default: T,
        first: &[E],
        second: &[E],
        pair_terms: impl Fn(T, T, E) -> ([E; N], [E; N]) + Sync,
    ) -> (ExactPrefixTable<T>, [E; N])
    where
        T: Copy + Send + Sync,
        E: Field + Unreduced,
    {
        if self.explicit_len == 0 {
            return (
                ExactPrefixTable {
                    domain_len: self.domain_len,
                    explicit: Vec::new(),
                    default,
                },
                [E::zero(); N],
            );
        }
        let pair_count = self.explicit_len.div_ceil(2);
        debug_assert!(pair_count <= first.len() * second.len());
        let mut explicit = uninitialized_fold_output::<T>(self.explicit_len);
        let sums = fill_uninit_and_accumulate(
            &mut explicit,
            pair_count,
            (first, second),
            default,
            |pair_index, has_right| {
                (
                    value_at(2 * pair_index),
                    has_right.then(|| value_at(2 * pair_index + 1)),
                )
            },
            pair_terms,
        );
        // SAFETY: Every chunk writes `2 * local` (and `2 * local + 1` when in bounds)
        // for `pair_index in block_start..block_end`, initializing all `0..self.explicit_len` slots.
        let explicit = unsafe { assume_initialized_fold_output(explicit) };
        (
            ExactPrefixTable {
                domain_len: self.domain_len,
                explicit,
                default,
            },
            sums,
        )
    }
}

impl<T: Copy> ExactPrefixTable<T> {
    pub(crate) fn new(domain_len: usize, explicit: Vec<T>, default: T) -> Result<Self, AkitaError> {
        let layout = ExactPrefixLayout::new(domain_len, explicit.len())?;
        Ok(Self {
            domain_len: layout.domain_len,
            explicit,
            default,
        })
    }

    pub(crate) fn domain_len(&self) -> usize {
        self.domain_len
    }

    pub(crate) fn explicit_len(&self) -> usize {
        self.explicit.len()
    }

    pub(crate) fn default_value(&self) -> T {
        self.default
    }

    #[inline(always)]
    pub(crate) fn value_or_default(&self, index: usize) -> T {
        self.explicit.get(index).copied().unwrap_or(self.default)
    }

    pub(crate) fn fold_in_place(
        &mut self,
        fold_pair: impl Fn(T, T) -> T + Sync,
    ) -> Result<(), AkitaError>
    where
        T: Send + Sync,
    {
        if self.domain_len < 2 {
            return Err(AkitaError::Internal(
                "cannot fold a one-element exact-prefix table".to_string(),
            ));
        }
        let next_explicit_len = self.explicit.len().div_ceil(2);
        let default = self.default;
        #[cfg(feature = "parallel")]
        if next_explicit_len >= EXACT_PREFIX_SEQUENTIAL_LEN {
            let source: &[T] = &self.explicit;
            let folded: Vec<T> = (0..next_explicit_len)
                .into_par_iter()
                .with_min_len(EXACT_PREFIX_SEQUENTIAL_LEN / 2)
                .map(|pair_index| {
                    let left = source[2 * pair_index];
                    let right = source.get(2 * pair_index + 1).copied().unwrap_or(default);
                    fold_pair(left, right)
                })
                .collect();
            self.explicit = folded;
            self.default = fold_pair(self.default, self.default);
            self.domain_len /= 2;
            return Ok(());
        }

        for pair_index in 0..next_explicit_len {
            let left = self.explicit[2 * pair_index];
            let right = self
                .explicit
                .get(2 * pair_index + 1)
                .copied()
                .unwrap_or(default);
            self.explicit[pair_index] = fold_pair(left, right);
        }
        self.default = fold_pair(self.default, self.default);
        self.explicit.truncate(next_explicit_len);
        self.domain_len /= 2;
        Ok(())
    }

    /// Folds the table in place and immediately accumulates split-equality pair
    /// terms for the next round in a single memory pass.
    pub(super) fn fold_and_accumulate_pair_terms<E: Field + Unreduced, const N: usize>(
        &mut self,
        fold_pair: impl Fn(T, T) -> T + Sync,
        first: &[E],
        second: &[E],
        pair_terms: impl Fn(T, T, E) -> ([E; N], [E; N]) + Sync,
    ) -> Result<[E; N], AkitaError>
    where
        T: Send + Sync,
    {
        if self.domain_len < 4 {
            return Err(AkitaError::Internal(
                "fused exact-prefix fold requires domain length at least four".to_string(),
            ));
        }
        let next_explicit_len = self.explicit.len().div_ceil(2);
        let next_pair_count = next_explicit_len.div_ceil(2);
        let default = self.default;
        let next_default = fold_pair(default, default);
        debug_assert!(next_pair_count <= first.len() * second.len());

        let block_count = next_pair_count.div_ceil(first.len());
        let min_blocks = (MIN_PARALLEL_PAIR_WORK / 2)
            .div_ceil(first.len().max(1))
            .max(1);
        let run_serial = !cfg!(feature = "parallel")
            || next_pair_count < MIN_PARALLEL_PAIR_WORK
            || block_count < 2 * min_blocks;

        if run_serial {
            let sums = if E::SUM_IS_EXACT {
                fold_serial_in_place_with::<T, E, ExactAcc<E>, N>(
                    &mut self.explicit,
                    (next_explicit_len, next_pair_count),
                    (default, next_default),
                    (first, second),
                    &fold_pair,
                    &pair_terms,
                )
            } else {
                fold_serial_in_place_with::<T, E, DirectAcc<E>, N>(
                    &mut self.explicit,
                    (next_explicit_len, next_pair_count),
                    (default, next_default),
                    (first, second),
                    &fold_pair,
                    &pair_terms,
                )
            };
            self.default = next_default;
            self.explicit.truncate(next_explicit_len);
            self.domain_len /= 2;
            return Ok(sums);
        }

        let source: &[T] = &self.explicit;
        let mut next_explicit = uninitialized_fold_output::<T>(next_explicit_len);
        let sums = fill_uninit_and_accumulate(
            &mut next_explicit,
            next_pair_count,
            (first, second),
            next_default,
            |pair_index, has_right| {
                let s = 4 * pair_index;
                let left = fold_pair(source[s], source.get(s + 1).copied().unwrap_or(default));
                let right = has_right.then(|| {
                    fold_pair(source[s + 2], source.get(s + 3).copied().unwrap_or(default))
                });
                (left, right)
            },
            pair_terms,
        );
        // SAFETY: Every chunk writes `2 * local` (and `2 * local + 1` when in bounds)
        // for `pair_index in block_start..block_end`, initializing all `0..next_explicit_len` slots.
        self.explicit = unsafe { assume_initialized_fold_output(next_explicit) };
        self.default = next_default;
        self.domain_len /= 2;
        Ok(sums)
    }

    pub(crate) fn final_value(&self) -> Option<T> {
        (self.domain_len == 1).then(|| self.value_or_default(0))
    }
}

/// Equality weight of the fully implicit pair suffix in one eq-factored round.
pub(super) struct SplitEqualitySuffixMass<'a, E: Field> {
    first: &'a [E],
    second: &'a [E],
}

impl<'a, E: Field> SplitEqualitySuffixMass<'a, E> {
    pub(super) fn new(first: &'a [E], second: &'a [E]) -> Result<Self, AkitaError> {
        if first.is_empty()
            || second.is_empty()
            || !first.len().is_power_of_two()
            || !second.len().is_power_of_two()
        {
            return Err(AkitaError::Internal(
                "split-equality tables must have nonzero power-of-two lengths".to_string(),
            ));
        }
        Ok(Self { first, second })
    }

    pub(super) fn weight_from(&self, first_implicit_pair: usize) -> Result<E, AkitaError> {
        let pair_count = self
            .first
            .len()
            .checked_mul(self.second.len())
            .ok_or_else(|| {
                AkitaError::Internal("split-equality pair count overflow".to_string())
            })?;
        if first_implicit_pair > pair_count {
            return Err(AkitaError::Internal(format!(
                "split-equality implicit pair offset: expected {pair_count}, \
                 actual {first_implicit_pair}"
            )));
        }
        if first_implicit_pair == pair_count {
            return Ok(E::zero());
        }
        let first_index = first_implicit_pair % self.first.len();
        let second_index = first_implicit_pair / self.first.len();
        let first_tail = self.first[first_index..]
            .iter()
            .copied()
            .fold(E::zero(), |sum, value| sum + value);
        let first_total = self
            .first
            .iter()
            .copied()
            .fold(E::zero(), |sum, value| sum + value);
        let second_tail = self.second[second_index + 1..]
            .iter()
            .copied()
            .fold(E::zero(), |sum, value| sum + value);
        Ok(self.second[second_index] * first_tail + second_tail * first_total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use akita_algebra::eq_poly::EqPolynomial;
    use akita_algebra::split_eq::GruenSplitEq;
    use jolt_field::{Fold, Prime128Offset275, Ring, Zero};

    type F = Prime128Offset275;

    #[test]
    fn generated_prefix_uses_the_checked_layout() {
        for domain_len in [1, 2, 4, 8, 16] {
            for explicit_len in 0..=domain_len {
                let layout = ExactPrefixLayout::new(domain_len, explicit_len).unwrap();
                let table = layout.materialize(|index| index + 3, 91);
                assert_eq!(table.domain_len(), domain_len);
                assert_eq!(table.explicit, (3..explicit_len + 3).collect::<Vec<_>>());
                assert_eq!(table.default_value(), 91);
            }
        }
    }

    #[test]
    fn generated_prefix_rejects_invalid_shapes_before_materialization() {
        for domain_len in [0, 3] {
            assert!(matches!(ExactPrefixLayout::new(domain_len, 0),
            Err(AkitaError::Internal(message)) if message == format!(
                "exact-prefix domain length must be a nonzero power of two; got {domain_len}"
            )));
        }
        assert!(
            matches!(ExactPrefixLayout::new(4, 5), Err(AkitaError::Internal(message))
            if message == "exact-prefix explicit table length: expected 4, actual 5")
        );
    }

    #[test]
    fn exact_prefix_fold_matches_padded_table_for_every_short_prefix() {
        let challenge = F::from_u64(17);
        for domain_len in [2, 4, 8, 16] {
            for explicit_len in 0..=domain_len {
                let default = F::from_u64(91);
                let explicit = (0..explicit_len)
                    .map(|index| F::from_u64(index as u64 + 3))
                    .collect::<Vec<_>>();
                let mut compact =
                    ExactPrefixTable::new(domain_len, explicit.clone(), default).unwrap();
                let mut padded = explicit;
                padded.resize(domain_len, default);
                while padded.len() > 1 {
                    compact
                        .fold_in_place(|left, right| left + challenge * (right - left))
                        .unwrap();
                    for pair_index in 0..padded.len() / 2 {
                        let left = padded[2 * pair_index];
                        let right = padded[2 * pair_index + 1];
                        padded[pair_index] = left + challenge * (right - left);
                    }
                    padded.truncate(padded.len() / 2);
                }
                assert_eq!(compact.final_value(), Some(padded[0]));
            }
        }
    }

    #[test]
    fn exact_prefix_fold_matches_dense_table_across_parallel_waves() {
        let domain_len = 1 << 16;
        let challenge = F::from_u64(17);
        let default = F::from_u64(91);
        let output_boundaries = [
            EXACT_PREFIX_SEQUENTIAL_LEN,
            2 * EXACT_PREFIX_SEQUENTIAL_LEN,
            4 * EXACT_PREFIX_SEQUENTIAL_LEN,
            8 * EXACT_PREFIX_SEQUENTIAL_LEN,
        ];
        let explicit_lengths = output_boundaries.into_iter().flat_map(|boundary| {
            [
                2 * boundary - 1,
                2 * boundary,
                (2 * boundary + 1).min(domain_len),
            ]
        });

        for explicit_len in explicit_lengths {
            let explicit = (0..explicit_len)
                .map(|index| F::from_u64(index as u64 + 3))
                .collect::<Vec<_>>();
            let mut compact = ExactPrefixTable::new(domain_len, explicit.clone(), default).unwrap();
            let mut expected = explicit;
            expected.resize(domain_len, default);

            compact
                .fold_in_place(|left, right| left + challenge * (right - left))
                .unwrap();
            for pair_index in 0..domain_len / 2 {
                let left = expected[2 * pair_index];
                let right = expected[2 * pair_index + 1];
                expected[pair_index] = left + challenge * (right - left);
            }
            expected.truncate(domain_len / 2);

            assert_eq!(
                compact.explicit,
                expected[..explicit_len.div_ceil(2)],
                "explicit length {explicit_len}"
            );
            assert_eq!(compact.default, default);
            assert_eq!(compact.domain_len, domain_len / 2);
        }
    }

    #[test]
    fn split_equality_suffix_matches_dense_sum_at_every_boundary() {
        let point = [
            F::from_u64(2),
            F::from_u64(3),
            F::from_u64(5),
            F::from_u64(7),
        ];
        let first = EqPolynomial::evals(&point[..2]).unwrap();
        let second = EqPolynomial::evals(&point[2..]).unwrap();
        let suffix = SplitEqualitySuffixMass::new(&first, &second).unwrap();
        let dense = (0..first.len() * second.len())
            .map(|pair_index| first[pair_index % first.len()] * second[pair_index / first.len()])
            .collect::<Vec<_>>();
        for first_implicit_pair in 0..=dense.len() {
            let expected = dense[first_implicit_pair..]
                .iter()
                .copied()
                .fold(F::zero(), |sum, value| sum + value);
            assert_eq!(suffix.weight_from(first_implicit_pair).unwrap(), expected);
        }
    }

    #[test]
    fn split_equality_suffix_matches_dense_sum_after_every_bind() {
        let point = [
            F::from_u64(2),
            F::from_u64(3),
            F::from_u64(5),
            F::from_u64(7),
            F::from_u64(11),
        ];
        let mut split_eq = GruenSplitEq::new(&point).unwrap();
        for round in 0..point.len() {
            let (first, second) = split_eq.remaining_eq_tables();
            let suffix = SplitEqualitySuffixMass::new(first, second).unwrap();
            let dense = (0..first.len() * second.len())
                .map(|pair_index| {
                    first[pair_index % first.len()] * second[pair_index / first.len()]
                })
                .collect::<Vec<_>>();
            for first_implicit_pair in 0..=dense.len() {
                let expected = dense[first_implicit_pair..]
                    .iter()
                    .copied()
                    .fold(F::zero(), |sum, value| sum + value);
                assert_eq!(suffix.weight_from(first_implicit_pair).unwrap(), expected);
            }
            split_eq.bind(F::from_u64(round as u64 + 13));
        }
    }

    fn check_fused_pair_terms<E: Field + Ring + Fold + Unreduced>() {
        use super::super::round_accumulation::accumulate_equality_weighted_pair_terms;

        let pair_terms =
            |left: E, right: E, w: E| ([left, right, right - left, left * right], [w; 4]);
        let ref_sums = |tbl: &ExactPrefixTable<E>, first: &[E], second: &[E]| {
            accumulate_equality_weighted_pair_terms(
                first,
                second,
                tbl.explicit_len().div_ceil(2),
                |p, w| {
                    pair_terms(
                        tbl.value_or_default(2 * p),
                        tbl.value_or_default(2 * p + 1),
                        w,
                    )
                },
            )
        };

        let mut tiny = ExactPrefixTable::new(2, vec![E::from_u64(5)], E::from_u64(3)).unwrap();
        assert!(matches!(
            tiny.fold_and_accumulate_pair_terms(
                |a, b| a + b,
                &[E::one()],
                &[E::one()],
                |a, b, w| ([a, b], [w, w])
            ),
            Err(AkitaError::Internal(_))
        ));

        let vals = [E::zero(), E::one(), -E::one(), E::from_u64(17)];
        for &(domain_len, lens) in &[
            (16usize, &[0usize, 1, 2, 3, 5, 15, 16][..]),
            (4096, &[511, 512, 513, 1025, 4096]),
        ] {
            let num_vars = domain_len.trailing_zeros() as usize;
            let eq_point: Vec<E> = (0..num_vars)
                .map(|i| {
                    if i % 4 == 3 {
                        E::from_u64((i * 7 + 5) as u64)
                    } else {
                        vals[i % 4]
                    }
                })
                .collect();
            let base_eq = GruenSplitEq::new(&eq_point).unwrap();
            let (m_first, m_second) = base_eq.remaining_eq_tables();
            let value_at = |i: usize| {
                if i % 4 == 3 {
                    E::from_u64((i * 17 + 11) as u64)
                } else {
                    vals[i % 4]
                }
            };
            for &default in &[E::zero(), E::from_u64(43)] {
                for &explicit_len in lens {
                    let layout = ExactPrefixLayout::new(domain_len, explicit_len).unwrap();
                    let (fused, fsums) = layout.materialize_and_accumulate_pair_terms(
                        value_at, default, m_first, m_second, pair_terms,
                    );
                    let r = layout.materialize(value_at, default);
                    assert_eq!(
                        (&fused.explicit, fused.default, fused.domain_len),
                        (&r.explicit, r.default, r.domain_len)
                    );
                    assert_eq!(fsums, ref_sums(&r, m_first, m_second));
                }
            }
            for &challenge in &vals {
                let mut split_eq = GruenSplitEq::new(&eq_point).unwrap();
                split_eq.bind(challenge);
                let (first, second) = split_eq.remaining_eq_tables();
                let ctx = E::precompute(challenge);
                for &explicit_len in lens {
                    let explicit: Vec<E> = (0..explicit_len)
                        .map(|i| E::from_u64((i * 13 + 7) as u64))
                        .collect();
                    let mut fused =
                        ExactPrefixTable::new(domain_len, explicit.clone(), E::from_u64(19))
                            .unwrap();
                    let mut r =
                        ExactPrefixTable::new(domain_len, explicit, E::from_u64(19)).unwrap();
                    let fsums = fused
                        .fold_and_accumulate_pair_terms(
                            |a, b| E::fold_one(&ctx, a, b),
                            first,
                            second,
                            pair_terms,
                        )
                        .unwrap();
                    r.fold_in_place(|a, b| E::fold_one(&ctx, a, b)).unwrap();
                    assert_eq!(
                        (&fused.explicit, fused.default, fused.domain_len),
                        (&r.explicit, r.default, r.domain_len)
                    );
                    assert_eq!(fsums, ref_sums(&r, first, second));
                }
            }
        }
    }

    #[test]
    fn fused_materialize_and_fold_pair_terms_match_separate_passes() {
        use jolt_field::{Ext2, FpExt4, Prime32Offset99, Prime64Offset59};
        check_fused_pair_terms::<Prime128Offset275>();
        check_fused_pair_terms::<Ext2<Prime64Offset59>>();
        check_fused_pair_terms::<FpExt4<Prime32Offset99>>();
    }
}
