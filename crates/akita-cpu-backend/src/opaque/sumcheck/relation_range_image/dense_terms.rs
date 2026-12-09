use super::*;
use crate::opaque::sumcheck::par_fold_by_grain;
use std::mem::MaybeUninit;

impl<E: Field + Ring + Unreduced> RelationRangeImageProver<E> {
    /// Independently recompute the dense round constant before claim recovery.
    #[cfg(debug_assertions)]
    pub(super) fn debug_dense_round_at_zero(&self) -> Option<E> {
        let Phase::Coefficient {
            witness, relation, ..
        } = &self.phase
        else {
            return None;
        };
        let witness_at = |index| match witness {
            WitnessState::CompactPrefix(witness) => witness
                .view()
                .get(index)
                .map_or_else(E::zero, |w| E::from_i64(i64::from(w))),
            WitnessState::FoldedSuffix(witness) => {
                witness.get(index).copied().unwrap_or_else(E::zero)
            }
        };
        let witness_len = match witness {
            WitnessState::CompactPrefix(witness) => witness.len(),
            WitnessState::FoldedSuffix(witness) => witness.len(),
        };
        let mut at_zero = E::zero();
        for left in (0..witness_len).step_by(2) {
            let p0 = match relation {
                CoefficientRelation::Factored(weights) => {
                    self.state.factored_relation_pair(weights)(left).0
                }
                CoefficientRelation::ReducedDense(weights) => weights.evaluations()[left],
            };
            let t0 = self.state.linear_terms.pair_from_flat_index(left).0;
            at_zero += witness_at(left) * (p0 + t0);
        }
        at_zero += self.state.prev_norm_poly.as_ref()?.evaluate(E::zero());
        if let Some(additional) = &self.state.additional_relation_terms {
            at_zero += additional.debug_round_at_zero(witness_at);
        }
        Some(at_zero)
    }
}

impl<E: Field + Ring + Unreduced> RelationRoundState<E> {
    #[tracing::instrument(
        skip_all,
        name = "RelationRangeImageProver::compute_round_compact_dense_terms"
    )]
    fn compute_round_compact_dense_terms_with(
        &self,
        compact_witness: PackedSignedDigitView<'_>,
        live_pairs: usize,
        relation_pair: impl Fn(usize) -> (E, E) + Sync,
    ) -> (NormRoundTerms<'_, E>, RoundMessage<E>) {
        let recovery = self.split_eq.prepare_linear_q_recovery();
        let (norm, relation) = if recovery.is_some() {
            self.compute_round_compact_dense_terms_with_skip_linear::<true>(
                compact_witness,
                live_pairs,
                relation_pair,
            )
        } else {
            self.compute_round_compact_dense_terms_with_skip_linear::<false>(
                compact_witness,
                live_pairs,
                relation_pair,
            )
        };
        (NormRoundTerms::from_totals(norm, recovery), relation)
    }

    fn compute_round_compact_dense_terms_with_skip_linear<const SKIP_LINEAR: bool>(
        &self,
        compact_witness: PackedSignedDigitView<'_>,
        live_pairs: usize,
        relation_pair: impl Fn(usize) -> (E, E) + Sync,
    ) -> ([E; 3], RoundMessage<E>) {
        let (e_first, e_second) = self.split_eq.remaining_eq_tables();
        let num_first = e_first.len();
        let num_second = e_second.len();
        debug_assert!(live_pairs <= num_first * num_second);

        let live_rows = live_pairs.div_ceil(num_first);
        let identity = || {
            (
                FieldNorm::<E, SKIP_LINEAR>::zero(),
                [E::SmallProduct::zero(); 4],
            )
        };
        let fold = |(mut virt, mut rel): (FieldNorm<E, SKIP_LINEAR>, CompactRelAccum<E>),
                    j_high: usize| {
            let mut inner_virt = CompactNorm::<E, SKIP_LINEAR>::zero();
            let base = j_high * num_first;
            let row_pairs = live_pairs.saturating_sub(base).min(num_first);
            let witness_len = compact_witness.len();
            const CHUNK_PAIRS: usize = 128;
            let mut decoded = [0i8; CHUNK_PAIRS * 2];
            let mut chunk_start = 0usize;
            while chunk_start < row_pairs {
                let chunk_pairs = (row_pairs - chunk_start).min(CHUNK_PAIRS);
                let first_digit = 2 * (base + chunk_start);
                let avail_digits = witness_len.saturating_sub(first_digit).min(2 * chunk_pairs);
                if avail_digits > 0 {
                    compact_witness
                        .decode_range(first_digit, &mut decoded[..avail_digits])
                        .expect("validated compact witness range");
                }
                if avail_digits < 2 * chunk_pairs {
                    decoded[avail_digits..2 * chunk_pairs].fill(0);
                }
                let e_slice = &e_first[chunk_start..chunk_start + chunk_pairs];
                for (offset, &e_in) in e_slice.iter().enumerate() {
                    let j = base + chunk_start + offset;
                    let w0 = i64::from(decoded[2 * offset]);
                    let w1 = i64::from(decoded[2 * offset + 1]);
                    let dw = w1 - w0;

                    inner_virt.add(w0, dw, e_in);

                    let (p0, p1) = relation_pair(2 * j);
                    self.accumulate_fused_relation_linear_signed(&mut rel, w0, dw, 2 * j, p0, p1);
                }
                chunk_start += chunk_pairs;
            }

            let reduced_inner = inner_virt.reduce();
            let e_out = e_second[j_high];
            virt.scaled_add(e_out, reduced_inner);

            (virt, rel)
        };
        let (virt_coeffs, rel_accum) = par_fold_by_grain(
            cfg_into_iter!(0..live_rows),
            num_first,
            identity,
            fold,
            |(mut va, mut ra), (vb, rb)| {
                va.merge(vb);
                for (left, right) in ra.iter_mut().zip(rb) {
                    *left += right;
                }
                (va, ra)
            },
        );

        (virt_coeffs.totals(), reduce_compact_rel(rel_accum))
    }

    /// `(p(left), p(left + 1))` for the factored relation weight
    /// `p = alpha(coefficient) * lw(lane)` in a coefficient round.
    fn factored_relation_pair<'a>(
        &self,
        weights: &'a RelationWeightFactorization<E>,
    ) -> impl Fn(usize) -> (E, E) + Sync + 'a {
        debug_assert!(self.in_coefficient_round());
        let coefficient_width = self.current_coefficient_width();
        let coefficient_mask = (1usize << coefficient_width) - 1;
        let common_alpha_factor = weights.common_alpha_factor();
        let relation_lane_weights = weights.relation_lane_weights();
        let weight = move |index: usize| {
            common_alpha_factor[index & coefficient_mask]
                * relation_lane_weights[index >> coefficient_width]
        };
        move |left| (weight(left), weight(left + 1))
    }

    pub(super) fn compute_round_compact_dense_terms(
        &self,
        compact_witness: PackedSignedDigitView<'_>,
        weights: &RelationWeightFactorization<E>,
    ) -> (NormRoundTerms<'_, E>, RoundMessage<E>) {
        let relation_pair = self.factored_relation_pair(weights);
        self.compute_round_compact_dense_terms_with(
            compact_witness,
            compact_witness.len().div_ceil(2),
            relation_pair,
        )
    }

    pub(super) fn compute_round_compact_reduced_dense_terms(
        &self,
        compact_witness: PackedSignedDigitView<'_>,
        dense: &[E],
    ) -> (NormRoundTerms<'_, E>, RoundMessage<E>) {
        self.compute_round_compact_dense_terms_with(
            compact_witness,
            compact_witness.len().div_ceil(2),
            |left| (dense[left], dense[left + 1]),
        )
    }

    #[tracing::instrument(
        skip_all,
        name = "RelationRangeImageProver::compute_folded_dense_round_terms"
    )]
    fn compute_folded_dense_round_terms_with(
        &self,
        folded_witness: &[E],
        live_pairs: usize,
        relation_pair: impl Fn(usize) -> (E, E) + Sync,
    ) -> (NormRoundTerms<'_, E>, RoundMessage<E>) {
        let recovery = self.split_eq.prepare_linear_q_recovery();
        let (norm, relation) = if recovery.is_some() {
            self.compute_folded_dense_round_terms_with_skip_linear::<true>(
                folded_witness,
                live_pairs,
                relation_pair,
            )
        } else {
            self.compute_folded_dense_round_terms_with_skip_linear::<false>(
                folded_witness,
                live_pairs,
                relation_pair,
            )
        };
        (NormRoundTerms::from_totals(norm, recovery), relation)
    }

    fn compute_folded_dense_round_terms_with_skip_linear<const SKIP_LINEAR: bool>(
        &self,
        folded_witness: &[E],
        live_pairs: usize,
        relation_pair: impl Fn(usize) -> (E, E) + Sync,
    ) -> ([E; 3], RoundMessage<E>) {
        let (e_first, e_second) = self.split_eq.remaining_eq_tables();
        let num_first = e_first.len();
        let num_second = e_second.len();
        debug_assert!(live_pairs <= num_first * num_second);

        let live_rows = live_pairs.div_ceil(num_first);
        let identity = || (FieldNorm::<E, SKIP_LINEAR>::zero(), RoundMessage::zero());
        let fold = |(mut virt, mut rel): (FieldNorm<E, SKIP_LINEAR>, RoundMessage<E>),
                    j_high: usize| {
            let mut inner_virt = ProductNorm::<E, SKIP_LINEAR>::zero();
            let mut inner_rel = RelationPairAccumulator::<E>::zero();
            let base = j_high * num_first;
            let row_pairs = live_pairs.saturating_sub(base).min(num_first);
            let full_pairs = (folded_witness.len() / 2)
                .saturating_sub(base)
                .min(row_pairs);
            let mut add_pair = |j: usize, w0: E, w1: E, e_in: E| {
                let dw = w1 - w0;
                inner_virt.add(w0, dw, e_in);
                let (p0, p1) = relation_pair(2 * j);
                let (t0, t1) = self.linear_terms.pair_from_flat_index(2 * j);
                inner_rel.add_pair(w1, dw, p0 + t0, p1 + t1);
            };
            let full_slice = &folded_witness[2 * base..2 * (base + full_pairs)];
            for (j_low, (pair, &e_in)) in full_slice
                .as_chunks::<2>()
                .0
                .iter()
                .zip(&e_first[..full_pairs])
                .enumerate()
            {
                add_pair(base + j_low, pair[0], pair[1], e_in);
            }
            for (j_low, &e_in) in e_first[full_pairs..row_pairs].iter().enumerate() {
                let j = base + full_pairs + j_low;
                let w0 = folded_witness.get(2 * j).copied().unwrap_or_else(E::zero);
                let w1 = folded_witness
                    .get(2 * j + 1)
                    .copied()
                    .unwrap_or_else(E::zero);
                add_pair(j, w0, w1, e_in);
            }

            virt.scaled_add(e_second[j_high], inner_virt.reduce());
            rel.add_assign(inner_rel.finish());

            (virt, rel)
        };
        let (virt_coeffs, rel_coeffs) = par_fold_by_grain(
            cfg_into_iter!(0..live_rows),
            num_first,
            identity,
            fold,
            |(mut va, mut ra), (vb, rb)| {
                va.merge(vb);
                ra.add_assign(rb);
                (va, ra)
            },
        );
        (virt_coeffs.totals(), rel_coeffs)
    }

    pub(super) fn compute_folded_dense_round_terms(
        &self,
        folded_witness: &[E],
        weights: &RelationWeightFactorization<E>,
    ) -> (NormRoundTerms<'_, E>, RoundMessage<E>) {
        let relation_pair = self.factored_relation_pair(weights);
        self.compute_folded_dense_round_terms_with(
            folded_witness,
            folded_witness.len().div_ceil(2),
            relation_pair,
        )
    }

    pub(super) fn compute_folded_reduced_dense_round_terms(
        &self,
        folded_witness: &[E],
        dense: &[E],
    ) -> (NormRoundTerms<'_, E>, RoundMessage<E>) {
        self.compute_folded_dense_round_terms_with(
            folded_witness,
            folded_witness.len().div_ceil(2),
            |left| (dense[left], dense[left + 1]),
        )
    }
}

#[inline(always)]
fn fold_dense_pair<E: Field + Fold>(old_dense: &[E], left: usize, fold_ctx: &E::Ctx) -> E {
    let a = old_dense[left];
    let b = old_dense.get(left + 1).copied().unwrap_or_else(E::zero);
    if a.is_zero() && b.is_zero() {
        E::zero()
    } else {
        E::fold_one(fold_ctx, a, b)
    }
}

fn fold_dense_tail<E: Field + Fold>(
    old_dense: &[E],
    start: usize,
    tail_out: &mut [MaybeUninit<E>],
    fold_ctx: &E::Ctx,
) {
    const TAIL_CHUNK: usize = 4096;
    if tail_out.is_empty() {
        return;
    }
    let fill = |chunk_start: usize, chunk: &mut [MaybeUninit<E>]| {
        for (offset, dst) in chunk.iter_mut().enumerate() {
            dst.write(fold_dense_pair(
                old_dense,
                2 * (chunk_start + offset),
                fold_ctx,
            ));
        }
    };
    if tail_out.len() < 2 * TAIL_CHUNK {
        fill(start, tail_out);
    } else {
        cfg_chunks_mut!(tail_out, TAIL_CHUNK)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| fill(start + chunk_idx * TAIL_CHUNK, chunk));
    }
}

impl<E: Field + Ring + Unreduced + Fold> RelationRoundState<E> {
    pub(super) fn fold_reduced_dense_without_next_round(
        witness: &mut WitnessState<E>,
        weights: &mut DenseRelationWeights<E>,
        r: E,
    ) {
        let fold_ctx = E::precompute(r);
        let next_dense_len = weights.evaluations().len().div_ceil(2);
        match witness {
            WitnessState::CompactPrefix(compact_witness) => {
                let view = compact_witness.view();
                let fold_lut = Self::build_compact_w_fold_lut(view, r);
                *witness =
                    WitnessState::FoldedSuffix(Self::materialize_compact_witness(view, &fold_lut));
            }
            WitnessState::FoldedSuffix(folded_witness) => {
                let next_w_len = folded_witness.len().div_ceil(2);
                for idx in 0..next_w_len {
                    let a = folded_witness[2 * idx];
                    let b = folded_witness
                        .get(2 * idx + 1)
                        .copied()
                        .unwrap_or_else(E::zero);
                    folded_witness[idx] = E::fold_one(&fold_ctx, a, b);
                }
                folded_witness.truncate(next_w_len);
            }
        }
        let evals = weights.evaluations_mut();
        for idx in 0..next_dense_len {
            evals[idx] = fold_dense_pair(evals, 2 * idx, &fold_ctx);
        }
        weights.finish_in_place_fold(next_dense_len);
    }

    #[tracing::instrument(
        skip_all,
        name = "RelationRangeImageProver::fuse_reduced_dense_and_compute_next_round"
    )]
    pub(super) fn fuse_reduced_dense_and_compute_next_round(
        &mut self,
        witness: &mut WitnessState<E>,
        weights: &mut DenseRelationWeights<E>,
        r: E,
    ) {
        let skip_linear = self.split_eq.prepare_linear_q_recovery().is_some();
        let (virt_totals, rel_message) = if skip_linear {
            self.fuse_reduced_dense_with::<true>(witness, weights, r)
        } else {
            self.fuse_reduced_dense_with::<false>(witness, weights, r)
        };
        let recovery = self.split_eq.prepare_linear_q_recovery();
        let (message, norm_poly) = self.combine_terms(
            NormRoundTerms::from_totals(virt_totals, recovery),
            rel_message,
        );
        self.prev_norm_poly = Some(norm_poly);
        self.cached_round_message = Some(message);
    }

    fn fuse_reduced_dense_with<const SKIP_LINEAR: bool>(
        &self,
        witness: &mut WitnessState<E>,
        weights: &mut DenseRelationWeights<E>,
        r: E,
    ) -> ([E; 3], RoundMessage<E>) {
        let (e_first, e_second) = self.split_eq.remaining_eq_tables();
        let num_first = e_first.len();
        let fold_ctx = E::precompute(r);
        let old_dense_len = weights.evaluations().len();
        debug_assert!(old_dense_len >= 4 && old_dense_len.is_power_of_two());
        let next_dense_len = old_dense_len / 2;

        let next_w_len = match witness {
            WitnessState::CompactPrefix(c) => c.len().div_ceil(2),
            WitnessState::FoldedSuffix(f) => f.len().div_ceil(2),
        };
        let next_live_pairs = next_w_len.div_ceil(2);
        let (old_dense, witness_scratch, dense_scratch) =
            weights.prepare_fold_buffers(next_w_len, next_dense_len);
        let next_w = &mut witness_scratch.spare_capacity_mut()[..next_w_len];
        let next_dense = &mut dense_scratch.spare_capacity_mut()[..next_dense_len];
        let (next_dense_live, next_dense_tail) = next_dense.split_at_mut(2 * next_live_pairs);
        let write_pair = |j: usize,
                          j_low: usize,
                          w0: E,
                          w1_opt: Option<E>,
                          e_in: E,
                          w_chunk: &mut [MaybeUninit<E>],
                          d_chunk: &mut [MaybeUninit<E>],
                          inner_virt: &mut ProductNorm<E, SKIP_LINEAR>,
                          inner_rel: &mut RelationPairAccumulator<E>| {
            w_chunk[2 * j_low].write(w0);
            let w1 = match w1_opt {
                Some(val) => {
                    w_chunk[2 * j_low + 1].write(val);
                    val
                }
                None => E::zero(),
            };
            let s = 4 * j;
            let p0 = E::fold_one(&fold_ctx, old_dense[s], old_dense[s + 1]);
            let p1 = E::fold_one(&fold_ctx, old_dense[s + 2], old_dense[s + 3]);
            d_chunk[2 * j_low].write(p0);
            d_chunk[2 * j_low + 1].write(p1);
            let dw = w1 - w0;
            inner_virt.add(w0, dw, e_in);
            let (t0, t1) = self.linear_terms.pair_from_flat_index(2 * j);
            inner_rel.add_pair(w1, dw, p0 + t0, p1 + t1);
        };
        let identity = || (FieldNorm::<E, SKIP_LINEAR>::zero(), RoundMessage::zero());
        let reduce = |(mut va, mut ra): (FieldNorm<E, SKIP_LINEAR>, RoundMessage<E>), (vb, rb)| {
            va.merge(vb);
            ra.add_assign(rb);
            (va, ra)
        };
        let (virt_coeffs, rel_coeffs) = match witness {
            WitnessState::CompactPrefix(compact_witness) => {
                let compact_view = compact_witness.view();
                let witness_len = compact_view.len();
                let fold_lut = Self::build_compact_w_fold_lut(compact_view, r);
                par_fold_by_grain(
                    cfg_chunks_mut!(next_w, 2 * num_first)
                        .zip(cfg_chunks_mut!(next_dense_live, 2 * num_first))
                        .enumerate(),
                    num_first,
                    identity,
                    |(mut virt, mut rel), (j_high, (w_chunk, d_chunk))| {
                        let base = j_high * num_first;
                        let row_pairs = d_chunk.len() / 2;
                        let mut inner_virt = ProductNorm::<E, SKIP_LINEAR>::zero();
                        let mut inner_rel = RelationPairAccumulator::<E>::zero();
                        const CHUNK_PAIRS: usize = 128;
                        let mut decoded = [0i8; CHUNK_PAIRS * 4];
                        let mut chunk_start = 0usize;
                        while chunk_start < row_pairs {
                            let chunk_pairs = (row_pairs - chunk_start).min(CHUNK_PAIRS);
                            let first_digit = 4 * (base + chunk_start);
                            let avail =
                                witness_len.saturating_sub(first_digit).min(4 * chunk_pairs);
                            if avail > 0 {
                                compact_view
                                    .decode_range(first_digit, &mut decoded[..avail])
                                    .expect("validated compact witness range");
                            }
                            if avail < 4 * chunk_pairs {
                                decoded[avail..4 * chunk_pairs].fill(0);
                            }
                            for (offset, &e_in) in e_first[chunk_start..chunk_start + chunk_pairs]
                                .iter()
                                .enumerate()
                            {
                                let j_low = chunk_start + offset;
                                let w0 = fold_lut.fold(
                                    i16::from(decoded[4 * offset]),
                                    i16::from(decoded[4 * offset + 1]),
                                );
                                let w1 = (2 * j_low + 1 < w_chunk.len()).then(|| {
                                    fold_lut.fold(
                                        i16::from(decoded[4 * offset + 2]),
                                        i16::from(decoded[4 * offset + 3]),
                                    )
                                });
                                write_pair(
                                    base + j_low,
                                    j_low,
                                    w0,
                                    w1,
                                    e_in,
                                    w_chunk,
                                    d_chunk,
                                    &mut inner_virt,
                                    &mut inner_rel,
                                );
                            }
                            chunk_start += chunk_pairs;
                        }
                        virt.scaled_add(e_second[j_high], inner_virt.reduce());
                        rel.add_assign(inner_rel.finish());
                        (virt, rel)
                    },
                    reduce,
                )
            }
            WitnessState::FoldedSuffix(folded_witness) => {
                let old_w: &[E] = folded_witness;
                let full_quads = old_w.len() / 4;
                par_fold_by_grain(
                    cfg_chunks_mut!(next_w, 2 * num_first)
                        .zip(cfg_chunks_mut!(next_dense_live, 2 * num_first))
                        .enumerate(),
                    num_first,
                    identity,
                    |(mut virt, mut rel), (j_high, (w_chunk, d_chunk))| {
                        let base = j_high * num_first;
                        let row_pairs = d_chunk.len() / 2;
                        let row_full_quads = full_quads.saturating_sub(base).min(row_pairs);
                        let mut inner_virt = ProductNorm::<E, SKIP_LINEAR>::zero();
                        let mut inner_rel = RelationPairAccumulator::<E>::zero();
                        for (j_low, &e_in) in e_first[..row_pairs].iter().enumerate() {
                            let j = base + j_low;
                            let s = 4 * j;
                            let (w0, w1) = if j_low < row_full_quads {
                                (
                                    E::fold_one(&fold_ctx, old_w[s], old_w[s + 1]),
                                    Some(E::fold_one(&fold_ctx, old_w[s + 2], old_w[s + 3])),
                                )
                            } else {
                                let w0 = E::fold_one(
                                    &fold_ctx,
                                    old_w[s],
                                    old_w.get(s + 1).copied().unwrap_or_else(E::zero),
                                );
                                let w1 = (2 * j_low + 1 < w_chunk.len()).then(|| {
                                    E::fold_one(
                                        &fold_ctx,
                                        old_w[s + 2],
                                        old_w.get(s + 3).copied().unwrap_or_else(E::zero),
                                    )
                                });
                                (w0, w1)
                            };
                            write_pair(
                                j,
                                j_low,
                                w0,
                                w1,
                                e_in,
                                w_chunk,
                                d_chunk,
                                &mut inner_virt,
                                &mut inner_rel,
                            );
                        }
                        virt.scaled_add(e_second[j_high], inner_virt.reduce());
                        rel.add_assign(inner_rel.finish());
                        (virt, rel)
                    },
                    reduce,
                )
            }
        };
        fold_dense_tail(old_dense, 2 * next_live_pairs, next_dense_tail, &fold_ctx);
        // SAFETY: Every `w_chunk` initializes all `next_w_len` slots, and every `d_chunk`
        // plus `fold_dense_tail` initializes all `next_dense_len` slots.
        unsafe {
            witness_scratch.set_len(next_w_len);
            dense_scratch.set_len(next_dense_len);
        }
        match witness {
            WitnessState::CompactPrefix(_) => {
                let mut next_w = Vec::new();
                weights.swap_witness_scratch(&mut next_w);
                *witness = WitnessState::FoldedSuffix(next_w);
            }
            WitnessState::FoldedSuffix(folded_witness) => {
                weights.swap_witness_scratch(folded_witness);
            }
        }
        weights.commit_dense_scratch_fold(next_dense_len);
        (virt_coeffs.totals(), rel_coeffs)
    }
}

impl<E: Field + Ring + Unreduced> RelationRangeImageProver<E> {
    #[cfg(test)]
    pub(super) fn compute_round_compact_dense_polys(
        &self,
        compact_witness: PackedSignedDigitView<'_>,
    ) -> (UnivariatePoly<E>, UnivariatePoly<E>) {
        let weights = self
            .quotient_weights()
            .expect("factored dense test helper requires quotient weights");
        let (virt_terms, relation_message) = self
            .state
            .compute_round_compact_dense_terms(compact_witness, weights);
        let relation_pair = self.state.factored_relation_pair(weights);
        let mut relation_claim = E::zero();
        for left in (0..compact_witness.len()).step_by(2) {
            let (p0, p1) = relation_pair(left);
            let (t0, t1) = self.state.linear_terms.pair_from_flat_index(left);
            let w0 = compact_witness.get(left).map_or(0, i8::from);
            let w1 = compact_witness.get(left + 1).map_or(0, i8::from);
            relation_claim +=
                E::from_i64(i64::from(w0)) * (p0 + t0) + E::from_i64(i64::from(w1)) * (p1 + t1);
        }
        (
            self.state.norm_poly_from_terms(virt_terms),
            relation_message.into_polynomial(relation_claim),
        )
    }
}
