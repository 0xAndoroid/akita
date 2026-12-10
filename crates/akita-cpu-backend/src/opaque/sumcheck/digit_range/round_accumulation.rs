use super::exact_prefix::SplitEqualitySuffixMass;
use jolt_field::solinas::parallel::*;
use jolt_field::{Field, Unreduced, Zero};

pub(super) const MIN_PARALLEL_PAIR_WORK: usize = 256;

pub(super) trait PairSumAcc<E: Field + Unreduced>: Copy + Send + Sync {
    fn zero() -> Self;
    fn add_mul(&mut self, lhs: E, rhs: E);
    #[cfg(feature = "parallel")]
    fn add_assign(&mut self, other: Self);
    fn reduce(self) -> E;
}

#[derive(Clone, Copy)]
pub(super) struct ExactAcc<E: Unreduced>(E::Product);

impl<E: Field + Unreduced> PairSumAcc<E> for ExactAcc<E> {
    #[inline(always)]
    fn zero() -> Self {
        Self(E::Product::zero())
    }
    #[inline(always)]
    fn add_mul(&mut self, lhs: E, rhs: E) {
        self.0 += lhs.mul_unreduced(rhs);
    }
    #[cfg(feature = "parallel")]
    #[inline(always)]
    fn add_assign(&mut self, other: Self) {
        self.0 += other.0;
    }
    #[inline(always)]
    fn reduce(self) -> E {
        E::reduce_product(self.0)
    }
}

#[derive(Clone, Copy)]
pub(super) struct DirectAcc<E>(E);

impl<E: Field + Unreduced> PairSumAcc<E> for DirectAcc<E> {
    #[inline(always)]
    fn zero() -> Self {
        Self(E::zero())
    }
    #[inline(always)]
    fn add_mul(&mut self, lhs: E, rhs: E) {
        self.0 += lhs * rhs;
    }
    #[cfg(feature = "parallel")]
    #[inline(always)]
    fn add_assign(&mut self, other: Self) {
        self.0 += other.0;
    }
    #[inline(always)]
    fn reduce(self) -> E {
        self.0
    }
}

#[cfg(feature = "parallel")]
#[inline(always)]
pub(super) fn sum_acc_array<E: Field + Unreduced, A: PairSumAcc<E>, const N: usize>(
    mut left: [A; N],
    right: [A; N],
) -> [A; N] {
    for (l, r) in left.iter_mut().zip(right) {
        l.add_assign(r);
    }
    left
}

fn accumulate_pair_terms_with<E: Field + Unreduced, A: PairSumAcc<E>, const N: usize>(
    first: &[E],
    second: &[E],
    explicit_pair_count: usize,
    pair_terms: impl Fn(usize, E) -> ([E; N], [E; N]) + Sync,
) -> [E; N] {
    let explicit_block_count = explicit_pair_count.div_ceil(first.len());
    let min_blocks = (MIN_PARALLEL_PAIR_WORK / 2)
        .div_ceil(first.len().max(1))
        .max(1);
    let run_serial = !cfg!(feature = "parallel")
        || explicit_pair_count < MIN_PARALLEL_PAIR_WORK
        || explicit_block_count < 2 * min_blocks;
    let accumulate_block = |mut outer: [A; N], second_index: usize| {
        let block_start = second_index * first.len();
        let block_end = explicit_pair_count.min(block_start + first.len());
        let mut inner = [A::zero(); N];
        for pair_index in block_start..block_end {
            let (factors, weighted) = pair_terms(pair_index, first[pair_index - block_start]);
            for ((dst, factor), w) in inner.iter_mut().zip(factors).zip(weighted) {
                dst.add_mul(factor, w);
            }
        }
        let second_weight = second[second_index];
        for (dst, acc) in outer.iter_mut().zip(inner) {
            dst.add_mul(second_weight, acc.reduce());
        }
        outer
    };
    #[cfg(feature = "parallel")]
    if !run_serial {
        return (0..explicit_block_count)
            .into_par_iter()
            .with_min_len(min_blocks)
            .fold(|| [A::zero(); N], accumulate_block)
            .reduce(|| [A::zero(); N], sum_acc_array)
            .map(A::reduce);
    }
    let _ = (run_serial, min_blocks);
    (0..explicit_block_count)
        .fold([A::zero(); N], accumulate_block)
        .map(A::reduce)
}

/// Sum `N` products over the explicit pairs of a split-equality round.
///
/// `pair_terms(pair_index, inner_weight)` returns two factor arrays whose
/// lane-wise products are the pair's terms, already scaled by its inner
/// equality weight. Each block of the inner table is summed first, then scaled
/// by its outer weight. Implicit pairs contribute nothing here, so callers use
/// this directly only for terms that vanish on a constant pair; see
/// [`accumulate_equality_weighted_values`] for terms that do not.
pub(super) fn accumulate_equality_weighted_pair_terms<E: Field + Unreduced, const N: usize>(
    first: &[E],
    second: &[E],
    explicit_pair_count: usize,
    pair_terms: impl Fn(usize, E) -> ([E; N], [E; N]) + Sync,
) -> [E; N] {
    debug_assert!(explicit_pair_count <= first.len() * second.len());
    if E::SUM_IS_EXACT {
        accumulate_pair_terms_with::<E, ExactAcc<E>, N>(
            first,
            second,
            explicit_pair_count,
            pair_terms,
        )
    } else {
        accumulate_pair_terms_with::<E, DirectAcc<E>, N>(
            first,
            second,
            explicit_pair_count,
            pair_terms,
        )
    }
}

/// Sum per-pair values over a split-equality round.
///
/// Explicit pairs contribute `values_at(pair_index)` weighted by their
/// equality weight; every implicit pair contributes `default_values`.
///
/// The explicit part is [`accumulate_equality_weighted_pair_terms`] with the
/// pair's values as the first factor and its inner equality weight as the
/// second. That function counts implicit pairs as zero, so the total equality
/// mass of the implicit suffix times `default_values` is added on top here.
pub(super) fn accumulate_equality_weighted_values<E: Field + Unreduced, const N: usize>(
    first: &[E],
    second: &[E],
    explicit_pair_count: usize,
    values_at: impl Fn(usize) -> [E; N] + Sync,
    default_values: [E; N],
) -> [E; N] {
    let mut values = accumulate_equality_weighted_pair_terms(
        first,
        second,
        explicit_pair_count,
        |pair_index, weight| (values_at(pair_index), [weight; N]),
    );
    let suffix_weight = SplitEqualitySuffixMass::new(first, second)
        .and_then(|suffix| suffix.weight_from(explicit_pair_count))
        .expect("split equality and exact prefix were validated at construction");
    for (value, default) in values.iter_mut().zip(default_values) {
        *value += suffix_weight * default;
    }
    values
}

/// Explicit entries per class below which a block-local histogram would spend
/// more on scaling its classes than on multiplying each entry's weight.
const MIN_BLOCK_ENTRIES_PER_CLASS: usize = 8;

fn accumulate_class_weights_with<E: Field + Unreduced, A: PairSumAcc<E>>(
    first: &[E],
    second: &[E],
    explicit_count: usize,
    class_count: usize,
    class_at: &(impl Fn(usize) -> usize + Sync),
) -> Vec<E> {
    let block_count = explicit_count.div_ceil(first.len());
    let bin_blocks = first.len() >= class_count * MIN_BLOCK_ENTRIES_PER_CLASS;
    let task_count = if explicit_count < MIN_PARALLEL_PAIR_WORK || block_count <= 1 {
        1
    } else {
        super::super::parallel_tasks(2).min(block_count).max(1)
    };
    let blocks_per_task = block_count.div_ceil(task_count).max(1);
    let run_task = |mut weights: Vec<A>, task_index: usize| {
        let blocks =
            task_index * blocks_per_task..block_count.min((task_index + 1) * blocks_per_task);
        let mut block_weights = vec![E::zero(); if bin_blocks { class_count } else { 0 }];
        for second_index in blocks {
            let block_start = second_index * first.len();
            let block_end = explicit_count.min(block_start + first.len());
            let second_weight = second[second_index];
            if bin_blocks {
                block_weights.fill(E::zero());
                for index in block_start..block_end {
                    block_weights[class_at(index)] += first[index - block_start];
                }
                for (weight, &block_weight) in weights.iter_mut().zip(&block_weights) {
                    if !block_weight.is_zero() {
                        weight.add_mul(second_weight, block_weight);
                    }
                }
            } else {
                for index in block_start..block_end {
                    weights[class_at(index)].add_mul(second_weight, first[index - block_start]);
                }
            }
        }
        weights
    };
    let reduced = if task_count == 1 {
        run_task(vec![A::zero(); class_count], 0)
    } else {
        cfg_fold_reduce!(
            0..task_count,
            || vec![A::zero(); class_count],
            run_task,
            |mut left: Vec<A>, right: Vec<A>| {
                for (l, r) in left.iter_mut().zip(right) {
                    l.add_assign(r);
                }
                left
            }
        )
    };
    reduced.into_iter().map(A::reduce).collect()
}

/// Sum class-indexed values over a split-equality round.
///
/// Equivalent to [`accumulate_equality_weighted_values`] with
/// `values_at(index) = class_values(class_at(index))`, for values that depend
/// on an entry only through a class below `class_count`. The equality weight is
/// first totalled per class and each class's values are multiplied once, so the
/// traversal costs at most one multiplication per entry instead of `N`. When
/// blocks are long relative to `class_count` the per-entry work is additions
/// only: a block's inner weights are binned by class and the bins are scaled by
/// the block's outer weight.
pub(super) fn accumulate_equality_weighted_class_values<E: Field + Unreduced, const N: usize>(
    first: &[E],
    second: &[E],
    explicit_count: usize,
    class_count: usize,
    class_at: impl Fn(usize) -> usize + Sync,
    class_values: impl Fn(usize) -> [E; N],
    default_values: [E; N],
) -> [E; N] {
    debug_assert!(explicit_count <= first.len() * second.len());
    let class_weights = if E::SUM_IS_EXACT {
        accumulate_class_weights_with::<E, ExactAcc<E>>(
            first,
            second,
            explicit_count,
            class_count,
            &class_at,
        )
    } else {
        accumulate_class_weights_with::<E, DirectAcc<E>>(
            first,
            second,
            explicit_count,
            class_count,
            &class_at,
        )
    };
    let suffix_weight = SplitEqualitySuffixMass::new(first, second)
        .and_then(|suffix| suffix.weight_from(explicit_count))
        .expect("split equality and exact prefix were validated at construction");
    let mut values = default_values.map(|default| suffix_weight * default);
    for (class, weight) in class_weights.into_iter().enumerate() {
        if weight.is_zero() {
            continue;
        }
        for (value, class_value) in values.iter_mut().zip(class_values(class)) {
            *value += weight * class_value;
        }
    }
    values
}

#[cfg(test)]
mod tests {
    use super::super::MAX_TREE_STAGE_Q_DEGREE;
    use super::*;
    use jolt_field::{FpExt4, Prime128Offset275, Prime32Offset99, Ring};

    fn check_blocked_accumulation<E: Field + Ring + Unreduced>() {
        // Inner tables below, at and above the block-binning threshold for
        // four classes.
        for first_len in [4, 16, 32, 64] {
            check_blocked_accumulation_with_inner_len::<E>(first_len);
        }
    }

    fn check_blocked_accumulation_with_inner_len<E: Field + Ring + Unreduced>(first_len: usize) {
        // A zero weight and a cancelling pair sit among generic weights.
        let mut first = (0..first_len)
            .map(|index| E::from_u64((index * index + 3 * index + 2) as u64))
            .collect::<Vec<_>>();
        first[1] = E::zero();
        first[3] = E::zero() - first[2];
        let second = [11, 13, 17, 19].map(E::from_u64);
        let rows = (0..first.len() * second.len())
            .map(|row| {
                std::array::from_fn(|coefficient| {
                    E::from_u64((row * 7 + coefficient * 3 + 1) as u64)
                })
            })
            .collect::<Vec<_>>();
        let default = [23, 29, 31, 37, 41].map(E::from_u64);

        for explicit_pair_count in 0..=rows.len() {
            let actual = accumulate_equality_weighted_values(
                &first,
                &second,
                explicit_pair_count,
                |pair_index| rows[pair_index],
                default,
            );
            let mut expected = [E::zero(); MAX_TREE_STAGE_Q_DEGREE + 1];
            for pair_index in 0..rows.len() {
                let row = if pair_index < explicit_pair_count {
                    rows[pair_index]
                } else {
                    default
                };
                let weight = first[pair_index % first.len()] * second[pair_index / first.len()];
                for (expected, row) in expected.iter_mut().zip(row) {
                    *expected += weight * row;
                }
            }
            assert_eq!(actual, expected);

            // Few classes bin each block; many classes weight each entry.
            for class_count in [1, 3, 4, rows.len()] {
                let class_rows = &rows[..class_count];
                let class_at = |index: usize| (index * 5 + 2) % class_count;
                assert_eq!(
                    accumulate_equality_weighted_class_values(
                        &first,
                        &second,
                        explicit_pair_count,
                        class_count,
                        class_at,
                        |class| class_rows[class],
                        default,
                    ),
                    accumulate_equality_weighted_values(
                        &first,
                        &second,
                        explicit_pair_count,
                        |index| class_rows[class_at(index)],
                        default,
                    )
                );
            }
        }
    }

    #[test]
    fn blocked_accumulation_matches_dense_for_canonical_fallback() {
        check_blocked_accumulation::<Prime128Offset275>();
    }

    #[test]
    fn blocked_accumulation_matches_dense_with_delayed_reduction() {
        type E = FpExt4<Prime32Offset99>;
        check_blocked_accumulation::<E>();
    }
}
