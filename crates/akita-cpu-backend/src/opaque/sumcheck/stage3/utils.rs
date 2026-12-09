use jolt_field::solinas::parallel::*;
use jolt_field::Field;

#[cfg(test)]
pub(super) fn product_claim<E: Field>(table: &[E], left_factor: &[E], right_factor: &[E]) -> E {
    let right_len = right_factor.len();
    cfg_fold_reduce!(
        0..left_factor.len(),
        E::zero,
        |mut acc, left_idx| {
            let left_weight = left_factor[left_idx];
            let row = &table[left_idx * right_len..(left_idx + 1) * right_len];
            for (&value, &right_weight) in row.iter().zip(right_factor) {
                acc += value * left_weight * right_weight;
            }
            acc
        },
        |lhs, rhs| lhs + rhs
    )
}

#[cfg(test)]
pub(super) fn accumulate_right_round<E: Field>(
    table: &[E],
    left_factor: &[E],
    right_factor: &[E],
) -> (E, E, E) {
    let right_len = right_factor.len();
    let half = right_len / 2;
    cfg_fold_reduce!(
        0..left_factor.len(),
        || (E::zero(), E::zero(), E::zero()),
        |(mut constant, mut linear, mut quadratic), left_idx| {
            let left_weight = left_factor[left_idx];
            let row_base = left_idx * right_len;
            for pair_idx in 0..half {
                let s0 = table[row_base + 2 * pair_idx];
                let s1 = table[row_base + 2 * pair_idx + 1];
                let f0 = left_weight * right_factor[2 * pair_idx];
                let f1 = left_weight * right_factor[2 * pair_idx + 1];
                let ds = s1 - s0;
                let df = f1 - f0;
                constant += s0 * f0;
                linear += s0 * df + ds * f0;
                quadratic += ds * df;
            }
            (constant, linear, quadratic)
        },
        |lhs, rhs| (lhs.0 + rhs.0, lhs.1 + rhs.1, lhs.2 + rhs.2)
    )
}

const PARALLEL_ROUND_THRESHOLD: usize = 2048;

#[inline]
fn accum_pair<E: Field>((c, l, q): (E, E, E), s0: E, s1: E, f0: E, f1: E) -> (E, E, E) {
    let ds = s1 - s0;
    let df = f1 - f0;
    (c + s0 * f0, l + s0 * df + ds * f0, q + ds * df)
}

pub(in crate::opaque::sumcheck) fn accumulate_left_round_unit<E: Field>(
    table: &[E],
    left_factor: &[E],
) -> (E, E, E) {
    let half = left_factor.len() / 2;
    let step = |acc, pair_idx: usize| {
        accum_pair(
            acc,
            table[2 * pair_idx],
            table[2 * pair_idx + 1],
            left_factor[2 * pair_idx],
            left_factor[2 * pair_idx + 1],
        )
    };
    if half < PARALLEL_ROUND_THRESHOLD {
        return (0..half).fold((E::zero(), E::zero(), E::zero()), step);
    }
    cfg_fold_reduce!(
        0..half,
        || (E::zero(), E::zero(), E::zero()),
        step,
        |lhs, rhs| (lhs.0 + rhs.0, lhs.1 + rhs.1, lhs.2 + rhs.2)
    )
}

fn fold_and_accumulate_chunk<E: Field>(
    table: &[E],
    factor: &[E],
    challenge: E,
    base_out: usize,
    t_out: &mut [E],
    f_out: &mut [E],
) -> (E, E, E) {
    let mut acc = (E::zero(), E::zero(), E::zero());
    for p in 0..t_out.len() / 2 {
        let i0 = base_out + 2 * p;
        let i1 = i0 + 1;
        let s0 = fold_pair(table[2 * i0], table[2 * i0 + 1], challenge);
        let s1 = fold_pair(table[2 * i1], table[2 * i1 + 1], challenge);
        let f0 = fold_pair(factor[2 * i0], factor[2 * i0 + 1], challenge);
        let f1 = fold_pair(factor[2 * i1], factor[2 * i1 + 1], challenge);
        t_out[2 * p] = s0;
        t_out[2 * p + 1] = s1;
        f_out[2 * p] = f0;
        f_out[2 * p + 1] = f1;
        acc = accum_pair(acc, s0, s1, f0, f1);
    }
    acc
}

pub(in crate::opaque::sumcheck) fn fold_and_accumulate_left_round<E: Field>(
    table: &[E],
    factor: &[E],
    challenge: E,
    next_table: &mut Vec<E>,
    next_factor: &mut Vec<E>,
) -> Option<(E, E, E)> {
    let next_len = table.len() / 2;
    next_table.resize(next_len, E::zero());
    next_factor.resize(next_len, E::zero());
    if next_len < 2 {
        if next_len == 1 {
            next_table[0] = fold_pair(table[0], table[1], challenge);
            next_factor[0] = fold_pair(factor[0], factor[1], challenge);
        }
        return None;
    }
    #[cfg(feature = "parallel")]
    if next_len / 2 >= PARALLEL_ROUND_THRESHOLD {
        use rayon::prelude::*;
        const CHUNK_ELEMS: usize = 2048;
        return Some(
            next_table
                .par_chunks_mut(CHUNK_ELEMS)
                .zip(next_factor.par_chunks_mut(CHUNK_ELEMS))
                .enumerate()
                .map(|(chunk_idx, (t_out, f_out))| {
                    fold_and_accumulate_chunk(
                        table,
                        factor,
                        challenge,
                        chunk_idx * CHUNK_ELEMS,
                        t_out,
                        f_out,
                    )
                })
                .reduce(
                    || (E::zero(), E::zero(), E::zero()),
                    |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2),
                ),
        );
    }
    Some(fold_and_accumulate_chunk(
        table,
        factor,
        challenge,
        0,
        next_table,
        next_factor,
    ))
}

#[cfg(test)]
pub(in crate::opaque::sumcheck) fn accumulate_left_round<E: Field>(
    table: &[E],
    left_factor: &[E],
    right_weight: E,
) -> (E, E, E) {
    let half = left_factor.len() / 2;
    cfg_fold_reduce!(
        0..half,
        || (E::zero(), E::zero(), E::zero()),
        |(mut constant, mut linear, mut quadratic), pair_idx| {
            let s0 = table[2 * pair_idx];
            let s1 = table[2 * pair_idx + 1];
            let f0 = left_factor[2 * pair_idx] * right_weight;
            let f1 = left_factor[2 * pair_idx + 1] * right_weight;
            let ds = s1 - s0;
            let df = f1 - f0;
            constant += s0 * f0;
            linear += s0 * df + ds * f0;
            quadratic += ds * df;
            (constant, linear, quadratic)
        },
        |lhs, rhs| (lhs.0 + rhs.0, lhs.1 + rhs.1, lhs.2 + rhs.2)
    )
}

pub(super) fn fold_pair<E: Field>(left: E, right: E, challenge: E) -> E {
    left + challenge * (right - left)
}

pub(in crate::opaque::sumcheck) fn fold_factor_in_place<E: Field>(
    factor: &mut Vec<E>,
    challenge: E,
) {
    let half = factor.len() / 2;
    *factor = cfg_into_iter!(0..half)
        .map(|idx| fold_pair(factor[2 * idx], factor[2 * idx + 1], challenge))
        .collect();
}

#[cfg(test)]
pub(super) fn fold_right_round<E: Field>(
    table: &mut Vec<E>,
    right_factor: &mut Vec<E>,
    challenge: E,
) {
    let right_len = right_factor.len();
    let half = right_len / 2;
    let left_len = table.len() / right_len;
    let mut folded = vec![E::zero(); left_len * half];
    cfg_chunks_mut!(&mut folded, half)
        .enumerate()
        .for_each(|(left_idx, row)| {
            let row_base = left_idx * right_len;
            for (pair_idx, slot) in row.iter_mut().enumerate() {
                *slot = fold_pair(
                    table[row_base + 2 * pair_idx],
                    table[row_base + 2 * pair_idx + 1],
                    challenge,
                );
            }
        });
    fold_factor_in_place(right_factor, challenge);
    *table = folded;
}

#[cfg(test)]
pub(super) fn fold_left_round<E: Field>(
    table: &mut Vec<E>,
    left_factor: &mut Vec<E>,
    challenge: E,
) {
    let half = left_factor.len() / 2;
    let folded_table = cfg_into_iter!(0..half)
        .map(|idx| fold_pair(table[2 * idx], table[2 * idx + 1], challenge))
        .collect();
    fold_factor_in_place(left_factor, challenge);
    *table = folded_table;
}

pub(in crate::opaque::sumcheck) fn fold_dense_left_round<E: Field>(
    table: &mut Vec<E>,
    challenge: E,
) {
    let half = table.len() / 2;
    *table = cfg_into_iter!(0..half)
        .map(|idx| fold_pair(table[2 * idx], table[2 * idx + 1], challenge))
        .collect();
}
