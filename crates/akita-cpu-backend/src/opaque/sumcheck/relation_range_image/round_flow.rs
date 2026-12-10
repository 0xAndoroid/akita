use super::*;
use akita_sumcheck::SumcheckKernel;
use jolt_poly::UnivariatePoly;

impl<E: Field + Ring + Unreduced + Fold> RelationRangeImageProver<E> {
    fn take_lane_device(&mut self) -> Result<(Vec<E>, LaneProduct<E>), AkitaError> {
        let Phase::LaneDevice { device } = mem::replace(
            &mut self.phase,
            Phase::Lane {
                witness: Vec::new(),
                lane: LaneProduct::new(Vec::new()),
            },
        ) else {
            unreachable!();
        };
        let (witness, weights) = device.into_lane_values()?;
        Ok((witness, LaneProduct::new(weights)))
    }

    fn install_device_lane_round(&mut self, norm_totals: [E; 3], rel_pair: [E; 2]) {
        let recovery = self.state.split_eq.prepare_linear_q_recovery();
        let rel_msg = RoundMessage {
            at_one: rel_pair[0],
            quadratic: rel_pair[1],
            cubic: E::zero(),
        };
        let (message, norm_poly) = self
            .state
            .combine_terms(NormRoundTerms::from_totals(norm_totals, recovery), rel_msg);
        self.state.prev_norm_poly = Some(norm_poly);
        self.state.cached_round_message = Some(message);
    }

    fn try_device_additional_message(
        &self,
        device: &mut dyn PrefixDevice<E>,
    ) -> Result<Option<Option<RoundMessage<E>>>, AkitaError> {
        match self.state.additional_relation_terms.as_ref() {
            None => Ok(Some(None)),
            Some(terms) => Ok(terms.round_message_from_device(device)?.map(Some)),
        }
    }

    fn finish_ingested_round(&mut self) -> Result<(), AkitaError> {
        if self.state.rounds_completed < self.state.num_vars {
            if self.state.cached_round_message.is_none() {
                self.state.cached_round_message = Some(
                    self.state
                        .compute_current_round_message_from_state(&mut self.phase)?,
                );
            }
        } else {
            self.state.cached_round_message = None;
        }
        Ok(())
    }
}

impl<E: Field + Ring + Unreduced + Fold> RelationRoundState<E> {
    fn compute_current_round_message_from_state(
        &mut self,
        phase: &mut Phase<E>,
    ) -> Result<RoundMessage<E>, AkitaError> {
        enum RoundComputation<'a, E: Field> {
            Message(RoundMessage<E>, UnivariatePoly<E>),
            Terms(NormRoundTerms<'a, E>, RoundMessage<E>),
        }

        let computation = match phase {
            Phase::CompactPrefix {
                weights,
                engine,
                witness,
            } => {
                let (message, norm) =
                    self.compact_prefix_round_message(engine, witness, weights)?;
                RoundComputation::Message(message, norm)
            }
            Phase::Coefficient {
                witness,
                relation: CoefficientRelation::ReducedDense(dense),
                ..
            } => {
                let (virt_terms, rel_terms) = match witness {
                    WitnessState::CompactPrefix(compact_witness) => self
                        .compute_round_compact_reduced_dense_terms(
                            compact_witness.view(),
                            dense.evaluations(),
                        ),
                    WitnessState::FoldedSuffix(folded_witness) => self
                        .compute_folded_reduced_dense_round_terms(
                            folded_witness,
                            dense.evaluations(),
                        ),
                };
                RoundComputation::Terms(virt_terms, rel_terms)
            }
            Phase::Coefficient {
                witness,
                relation: CoefficientRelation::Factored(weights),
                relation_moments,
            } => {
                if let Some(moments) = relation_moments {
                    let virt_terms = match witness {
                        WitnessState::CompactPrefix(compact_witness) => self
                            .compute_compact_partial_lane_coefficient_round_norm_terms(
                                compact_witness.view(),
                                weights,
                            ),
                        WitnessState::FoldedSuffix(folded_witness) => self
                            .compute_folded_partial_lane_coefficient_round_norm_terms(
                                folded_witness,
                                weights,
                            ),
                    };
                    let relation_coeffs =
                        moments.relation_message(weights.common_alpha_factor(), &self.linear_terms);
                    RoundComputation::Terms(virt_terms, relation_coeffs)
                } else {
                    let (message, norm) = self.compute_quotient_round_from_state(witness, weights);
                    RoundComputation::Message(message, norm)
                }
            }
            Phase::Lane { witness, lane } => {
                let (norm, relation) = lane.round_terms(
                    witness,
                    None,
                    self.split_eq.remaining_eq_tables(),
                    self.split_eq.prepare_linear_q_recovery(),
                );
                RoundComputation::Terms(norm, relation)
            }
            Phase::LaneDevice { .. } => {
                return Err(AkitaError::Internal(
                    "device lane phase did not cache its next round".into(),
                ));
            }
        };
        let (message, norm_poly) = match computation {
            RoundComputation::Message(message, norm_poly) => (message, norm_poly),
            RoundComputation::Terms(virt_terms, relation_message) => {
                self.combine_terms(virt_terms, relation_message)
            }
        };
        self.prev_norm_poly = Some(norm_poly);
        Ok(message)
    }
}

impl<E: Field + Ring + Unreduced> RelationRoundState<E> {
    fn compute_quotient_round_from_state(
        &self,
        witness: &WitnessState<E>,
        weights: &RelationWeightFactorization<E>,
    ) -> (RoundMessage<E>, UnivariatePoly<E>) {
        let (virt_terms, rel_coeffs) = match witness {
            WitnessState::CompactPrefix(compact_witness) => {
                if self.use_partial_lane_coefficient_round() {
                    self.compute_compact_partial_lane_coefficient_round_terms(
                        compact_witness.view(),
                        weights,
                    )
                } else {
                    self.compute_round_compact_dense_terms(compact_witness.view(), weights)
                }
            }
            WitnessState::FoldedSuffix(folded_witness) => {
                if self.use_partial_lane_coefficient_round() {
                    self.compute_folded_partial_lane_coefficient_round_terms(
                        folded_witness,
                        weights,
                    )
                } else {
                    self.compute_folded_dense_round_terms(folded_witness, weights)
                }
            }
        };
        self.combine_terms(virt_terms, rel_coeffs)
    }

    #[inline]
    pub(super) fn build_compact_w_fold_lut(
        compact_witness: PackedSignedDigitView<'_>,
        r: E,
    ) -> CompactPairFoldLut<E> {
        let bounds = compact_witness.bounds();
        CompactPairFoldLut::from_contiguous_range(
            -i16::from(bounds.negative_abs_max()),
            i16::from(bounds.positive_max()),
            r,
        )
    }

    pub(super) fn materialize_compact_witness(
        compact_witness: PackedSignedDigitView<'_>,
        fold_lut: &CompactPairFoldLut<E>,
    ) -> Vec<E> {
        use crate::opaque::sumcheck::{assume_initialized_fold_output, uninitialized_fold_output};
        use std::mem::MaybeUninit;

        let next_len = compact_witness.len().div_ceil(2);
        if next_len == 0 {
            return Vec::new();
        }
        let witness_len = compact_witness.len();
        const CHUNK_PAIRS: usize = 128;
        const TASK_PAIRS: usize = 2048;

        let fill_chunk = |pair_start: usize, out: &mut [MaybeUninit<E>]| {
            let mut decoded = [0i8; CHUNK_PAIRS * 2];
            let mut offset = 0usize;
            while offset < out.len() {
                let pairs = (out.len() - offset).min(CHUNK_PAIRS);
                let first_digit = 2 * (pair_start + offset);
                let avail = witness_len.saturating_sub(first_digit).min(2 * pairs);
                if avail > 0 {
                    compact_witness
                        .decode_range(first_digit, &mut decoded[..avail])
                        .expect("validated compact witness range");
                }
                if avail < 2 * pairs {
                    decoded[avail..2 * pairs].fill(0);
                }
                for k in 0..pairs {
                    out[offset + k].write(
                        fold_lut.fold(i16::from(decoded[2 * k]), i16::from(decoded[2 * k + 1])),
                    );
                }
                offset += pairs;
            }
        };

        let mut output = uninitialized_fold_output::<E>(next_len);
        if next_len < 2 * TASK_PAIRS {
            fill_chunk(0, &mut output);
        } else {
            cfg_chunks_mut!(output, TASK_PAIRS)
                .enumerate()
                .for_each(|(task, chunk)| fill_chunk(task * TASK_PAIRS, chunk));
        }
        // SAFETY: `fill_chunk` writes every slot in `0..out.len()` for every chunk
        // covering `0..next_len`, so the entire vector is initialized.
        unsafe { assume_initialized_fold_output(output) }
    }
}

impl<E: Field + Ring + Unreduced + Fold> RelationRoundState<E> {
    fn ingest_reduced_dense_challenge(
        &mut self,
        witness: &mut WitnessState<E>,
        weights: &mut DenseRelationWeights<E>,
        r: E,
    ) {
        self.split_eq.bind(r);
        self.linear_terms.fold_coefficients(r);
        let fuse_next_round = self.rounds_completed + 1 < self.coefficient_bits()
            && weights.evaluations().len() >= 4
            && weights.evaluations().len().is_power_of_two();
        if fuse_next_round {
            self.fuse_reduced_dense_and_compute_next_round(witness, weights, r);
        } else {
            Self::fold_reduced_dense_without_next_round(witness, weights, r);
        }
    }

    /// Bind `r` in a coefficient round of the factored relation outside the
    /// compact prefix. With partial lanes, a round followed by another
    /// coefficient round also computes and caches the next round's message.
    fn ingest_factored_coefficient_challenge(
        &mut self,
        witness: &mut WitnessState<E>,
        weights: &mut RelationWeightFactorization<E>,
        relation_moments: &mut Option<CoefficientRelationMoments<E>>,
        r: E,
    ) {
        self.split_eq.bind(r);
        self.linear_terms.fold_coefficients(r);
        if let Some(moments) = relation_moments.as_mut() {
            moments.bind(r);
        }
        let coeff_count = weights.common_alpha_factor().len();
        let partial_lanes = self.use_partial_lane_coefficient_round();
        let fuse_next_round = partial_lanes && self.rounds_completed + 1 < self.coefficient_bits();
        let mut next_alpha_factor = weights.common_alpha_factor().to_vec();
        fold_evals_in_place(&mut next_alpha_factor, r);
        let folded_witness = match &mut *witness {
            WitnessState::CompactPrefix(compact_witness) => {
                let compact_view = compact_witness.view();
                let fold_lut = Self::build_compact_w_fold_lut(compact_view, r);
                Self::materialize_compact_witness(compact_view, &fold_lut)
            }
            WitnessState::FoldedSuffix(folded_witness) if fuse_next_round => {
                if let Some(moments) = relation_moments.as_ref() {
                    let (next_folded_witness, virt_terms) = self
                        .fuse_folded_coefficients_and_compute_next_round_norm_terms(
                            folded_witness,
                            weights,
                            &next_alpha_factor,
                            r,
                        );
                    let rel_coeffs =
                        moments.relation_message(&next_alpha_factor, &self.linear_terms);
                    let (message, norm_poly) = self.combine_terms(virt_terms, rel_coeffs);
                    self.prev_norm_poly = Some(norm_poly);
                    self.cached_round_message = Some(message);
                    next_folded_witness
                } else {
                    let (next_folded_witness, virt_terms, rel_coeffs) = self
                        .fuse_folded_coefficients_and_compute_next_round(
                            folded_witness,
                            weights,
                            &next_alpha_factor,
                            r,
                        );
                    let (message, norm_poly) = self.combine_terms(virt_terms, rel_coeffs);
                    self.prev_norm_poly = Some(norm_poly);
                    self.cached_round_message = Some(message);
                    next_folded_witness
                }
            }
            WitnessState::FoldedSuffix(folded_witness) if partial_lanes => {
                Self::fold_folded_coefficients(folded_witness, self.live_lane_count, coeff_count, r)
            }
            WitnessState::FoldedSuffix(folded_witness) => {
                fold_evals_in_place(folded_witness, r);
                *weights.common_alpha_factor_mut() = next_alpha_factor;
                return;
            }
        };
        *weights.common_alpha_factor_mut() = next_alpha_factor;
        *witness = WitnessState::FoldedSuffix(folded_witness);
    }
}

impl<E: Field + Ring + Unreduced + Fold> SumcheckKernel<E> for RelationRangeImageProver<E> {
    fn num_rounds(&self) -> usize {
        self.state.num_vars
    }

    fn degree_bound(&self) -> usize {
        3
    }

    fn input_claim(&self) -> E {
        self.state.input_claim
    }

    fn round_polynomial(
        &mut self,
        _round: usize,
        previous_claim: E,
    ) -> Result<UnivariatePoly<E>, AkitaError> {
        let mut message = if let Some(message) = self.state.cached_round_message.take() {
            message
        } else {
            self.state
                .compute_current_round_message_from_state(&mut self.phase)?
        };
        if let Some(additional) = self
            .state
            .cached_additional_message
            .take()
            .or_else(|| self.additional_round_message())
        {
            message.add_assign(additional);
        }
        let polynomial = message.into_polynomial(previous_claim);
        #[cfg(debug_assertions)]
        if let Some(at_zero) = self.debug_dense_round_at_zero() {
            debug_assert_eq!(
                polynomial.evaluate(E::zero()),
                at_zero,
                "dense round constant disagrees with its folded oracle"
            );
        }
        Ok(polynomial)
    }

    fn bind_challenge(&mut self, _round: usize, r: E) -> Result<(), AkitaError> {
        let _span = tracing::info_span!("RelationRangeImageProver::fold_round").entered();
        self.state.cached_additional_message = None;
        if let Some(prev_norm_poly) = self.state.prev_norm_poly.take() {
            self.state.prev_norm_claim = prev_norm_poly.evaluate(r);
        }

        if let Phase::CompactPrefix {
            witness,
            weights,
            engine,
        } = &mut self.phase
        {
            let bound_after = engine.challenges().len() + 1;
            let last = engine.last_round();
            let bind_on_device = engine.has_device() && self.state.coefficient_bits() == last + 1;
            let stays_compact_prefix =
                bound_after < last || (bound_after == last && bind_on_device);

            self.state
                .ingest_compact_prefix_challenge(weights, engine, r);
            self.state.rounds_completed += 1;

            if stays_compact_prefix {
                let next_challenges = engine.challenges().to_vec();
                let mut additional = self.state.additional_relation_terms.take();
                let state_ref: &RelationRoundState<E> = &self.state;
                let witness_ref: &PackedSignedDigits = &*witness;
                let weights_ref: &RelationWeightFactorization<E> = &*weights;
                let (round_res, add_msg) = cfg_join!(
                    || state_ref.compact_prefix_round_message(engine, witness_ref, weights_ref),
                    || additional.as_mut().map(|terms| {
                        terms.bind(r);
                        terms.round_message_compact(witness_ref.view(), &next_challenges)
                    })
                );
                self.state.additional_relation_terms = additional;
                let (message, norm_poly) = round_res?;
                self.state.prev_norm_poly = Some(norm_poly);
                self.state.cached_round_message = Some(message);
                self.state.cached_additional_message = add_msg;
                return Ok(());
            }

            if bind_on_device && bound_after > last {
                assert_eq!(
                    weights.common_alpha_factor().len(),
                    1,
                    "lane transition requires every coefficient weight to be bound"
                );
                let weight_scale = weights.common_alpha_factor()[0];
                let mut lane = LaneProduct::new(weights.take_lane_weights());
                let live_lane_count = self.state.live_lane_count;
                let mut additional = self.state.additional_relation_terms.take();
                let linear_terms = &mut self.state.linear_terms;
                let try_device_lane = live_lane_count > HOST_LANE_TAIL
                    && self.state.rounds_completed < self.state.num_vars;
                let mut prep_host = || {
                    if let Some(terms) = additional.as_mut() {
                        terms.bind(r);
                    }
                    lane.prepare_weights(live_lane_count, weight_scale, linear_terms);
                };
                let (folded, lane) = if try_device_lane {
                    let (dev_res, ()) =
                        cfg_join!(|| engine.finish_root_prefix_device(r), &mut prep_host);
                    self.state.additional_relation_terms = additional;
                    if let Some(mut device) = dev_res? {
                        let (first, second) = self.state.split_eq.remaining_eq_tables();
                        let needs_linear =
                            self.state.split_eq.prepare_linear_q_recovery().is_none();
                        if device.enter_lane_phase(lane.weights())? {
                            if let Some((norm_totals, rel_pair)) =
                                device.lane_round(None, first, second, needs_linear)?
                            {
                                if let Some(add_msg) =
                                    self.try_device_additional_message(&mut *device)?
                                {
                                    self.install_device_lane_round(norm_totals, rel_pair);
                                    self.state.cached_additional_message = add_msg;
                                    self.phase = Phase::LaneDevice { device };
                                    drop(_span);
                                    return Ok(());
                                }
                            }
                            let (folded, weights) = device.into_lane_values()?;
                            (folded, LaneProduct::new(weights))
                        } else {
                            (device.into_values(None)?, lane)
                        }
                    } else {
                        (engine.finish_root_prefix(r)?, lane)
                    }
                } else {
                    let (folded_res, ()) =
                        cfg_join!(|| engine.finish_root_prefix(r), &mut prep_host);
                    self.state.additional_relation_terms = additional;
                    (folded_res?, lane)
                };
                self.phase = Phase::Lane {
                    witness: folded,
                    lane,
                };
                drop(_span);
                return self.finish_ingested_round();
            }

            let mut additional = self.state.additional_relation_terms.take();
            let (advance_res, ()) = cfg_join!(
                || self.state.advance_phase(&mut self.phase, Some(r)),
                || {
                    if let Some(terms) = additional.as_mut() {
                        terms.bind(r);
                    }
                }
            );
            self.state.additional_relation_terms = additional;
            advance_res?;
            drop(_span);
            return self.finish_ingested_round();
        }

        if let Phase::LaneDevice { device } = &mut self.phase {
            if self.state.rounds_completed + 1 < self.state.num_vars {
                self.state.split_eq.bind(r);
                let (first, second) = self.state.split_eq.remaining_eq_tables();
                let next_needs_linear = self.state.split_eq.prepare_linear_q_recovery().is_none();
                let mut additional = self.state.additional_relation_terms.take();
                let (round_res, ()) = cfg_join!(
                    || device.lane_round(Some(r), first, second, next_needs_linear),
                    || {
                        if let Some(terms) = additional.as_mut() {
                            terms.bind(r);
                        }
                    }
                );
                self.state.additional_relation_terms = additional;
                if let Some((norm_totals, rel_pair)) = round_res? {
                    self.state.live_lane_count = self.state.live_lane_count.div_ceil(2);
                    self.state.rounds_completed += 1;
                    let stay_on_device = device.lane_live_len() > HOST_LANE_TAIL
                        && self.state.rounds_completed + 1 < self.state.num_vars;
                    let add_msg = if stay_on_device {
                        match self.state.additional_relation_terms.as_ref() {
                            None => Some(None),
                            Some(terms) => {
                                terms.round_message_from_device(&mut **device)?.map(Some)
                            }
                        }
                    } else {
                        None
                    };
                    self.install_device_lane_round(norm_totals, rel_pair);
                    if let Some(add_msg) = add_msg {
                        self.state.cached_additional_message = add_msg;
                    } else {
                        let (witness, lane) = self.take_lane_device()?;
                        self.phase = Phase::Lane { witness, lane };
                    }
                    drop(_span);
                    return Ok(());
                }
                let (mut witness, mut lane) = self.take_lane_device()?;
                let (norm, relation) = lane.round_terms(
                    &mut witness,
                    Some(r),
                    self.state.split_eq.remaining_eq_tables(),
                    self.state.split_eq.prepare_linear_q_recovery(),
                );
                let (message, norm_poly) = self.state.combine_terms(norm, relation);
                self.state.prev_norm_poly = Some(norm_poly);
                self.state.cached_round_message = Some(message);
                self.phase = Phase::Lane { witness, lane };
                self.state.live_lane_count = self.state.live_lane_count.div_ceil(2);
                self.state.rounds_completed += 1;
                drop(_span);
                return Ok(());
            }
            let (witness, lane) = self.take_lane_device()?;
            self.phase = Phase::Lane { witness, lane };
        }

        if let Some(additional) = &mut self.state.additional_relation_terms {
            additional.bind(r);
        }

        match &mut self.phase {
            Phase::CompactPrefix { .. } | Phase::LaneDevice { .. } => unreachable!("handled above"),
            Phase::Coefficient {
                witness,
                relation: CoefficientRelation::Factored(weights),
                relation_moments,
            } => self.state.ingest_factored_coefficient_challenge(
                witness,
                weights,
                relation_moments,
                r,
            ),
            Phase::Coefficient {
                witness,
                relation: CoefficientRelation::ReducedDense(weights),
                ..
            } => self
                .state
                .ingest_reduced_dense_challenge(witness, weights, r),
            Phase::Lane { witness, lane } => {
                self.state.ingest_lane_product_challenge(witness, lane, r)
            }
        };
        self.state.rounds_completed += 1;
        self.state.advance_phase(&mut self.phase, Some(r))?;
        drop(_span);
        self.finish_ingested_round()
    }

    fn finish(&mut self) -> Result<(), AkitaError> {
        Ok(())
    }
}

#[cfg(test)]
impl<E: Field + Ring + Unreduced + Fold> SumcheckInstanceProver<E> for RelationRangeImageProver<E> {
    fn num_rounds(&self) -> usize {
        SumcheckKernel::num_rounds(self)
    }

    fn degree_bound(&self) -> usize {
        SumcheckKernel::degree_bound(self)
    }

    fn input_claim(&self) -> E {
        SumcheckKernel::input_claim(self)
    }

    fn compute_round_univariate(&mut self, round: usize, claim: E) -> UnivariatePoly<E> {
        self.round_polynomial(round, claim).unwrap()
    }

    fn ingest_challenge(&mut self, round: usize, challenge: E) {
        self.bind_challenge(round, challenge).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{Ext2, ExtField, Prime64Offset59};

    #[test]
    fn round_hooks_after_completion_panic() {
        use jolt_field::{One, Prime128Offset275 as E};
        use std::panic::{catch_unwind, AssertUnwindSafe};
        for compute in [true, false] {
            let mut prover = RelationRangeImageProver::<E>::new_virtual_only(
                vec![0; 8],
                &[E::one(); 3],
                E::zero(),
                8,
                2,
                1,
                2,
            )
            .unwrap();
            let mut claim = SumcheckInstanceProver::input_claim(&prover);
            let num_rounds = SumcheckInstanceProver::num_rounds(&prover);
            for round in 0..num_rounds {
                let polynomial = prover.compute_round_univariate(round, claim);
                let challenge = E::from_u64(3);
                claim = polynomial.evaluate(challenge);
                prover.ingest_challenge(round, challenge);
            }
            assert!(catch_unwind(AssertUnwindSafe(|| {
                if compute {
                    let _ = prover.compute_round_univariate(num_rounds, claim);
                } else {
                    prover.ingest_challenge(num_rounds, E::one());
                }
            }))
            .is_err());
        }
    }

    #[test]
    fn compact_fold_uses_stored_extrema_and_zero_padding() {
        type F = Prime64Offset59;
        type E = Ext2<F>;
        let r = E::from_base_fn(|i| F::from_u64(19 + 7 * i as u64));
        for digits in [
            vec![],
            vec![0],
            vec![3, 1, 2],
            vec![-4, -1, -2],
            vec![-128, 127, 0],
        ] {
            let witness = PackedSignedDigits::from_i8_digits_auto(digits.clone());
            let lut = RelationRoundState::<E>::build_compact_w_fold_lut(witness.view(), r);
            let mut values = digits;
            values.push(0);
            for &left in &values {
                for &right in &values {
                    let l = E::from_i64(i64::from(left));
                    let expected = l + r * (E::from_i64(i64::from(right)) - l);
                    assert_eq!(lut.fold(i16::from(left), i16::from(right)), expected);
                }
            }
        }
    }
}

#[cfg(test)]
mod round_message_tests {
    use super::*;
    use jolt_field::{One, Prime128Offset275};

    type E = Prime128Offset275;

    #[test]
    fn round_message_reconstructs_every_coefficient_from_the_sumcheck_claim() {
        let cases = [
            vec![E::from_u64(9)],
            vec![E::from_u64(7), E::from_u64(11)],
            vec![E::from_u64(5), E::from_u64(13), E::from_u64(17)],
            vec![
                E::from_u64(3),
                E::from_u64(19),
                E::from_u64(23),
                E::from_u64(29),
            ],
        ];
        for coefficients in cases {
            let expected = UnivariatePoly::new(coefficients);
            let claim = expected.evaluate(E::zero()) + expected.evaluate(E::one());
            let actual = RoundMessage::from_polynomial(&expected).into_polynomial(claim);
            assert_eq!(actual, expected);
        }
    }
}
