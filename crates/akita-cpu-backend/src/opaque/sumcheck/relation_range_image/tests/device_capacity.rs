use super::trace_prefix::two_source_linear_terms;
use super::*;
use crate::sources::packed_digits::PackedDigitsBacking;
use akita_algebra::offset_eq::eq_eval_at_index;
use akita_sumcheck::SumcheckKernel;
use std::sync::Arc;

fn unpack_3bit_quad_classes(backing: PackedDigitsBacking<'_>, live: usize) -> Vec<u16> {
    let encoded = backing.encoded;
    let digit = |index: usize| {
        let bit = index * 3;
        let next = encoded.get(bit / 8 + 1).copied().unwrap_or(0);
        let raw = ((u16::from(encoded[bit / 8]) | (u16::from(next) << 8)) >> (bit % 8)) & 7;
        let signed = if raw < 4 { raw as i16 } else { raw as i16 - 8 };
        (signed + 4) as u16
    };
    (0..live / 4)
        .map(|i| (0..4).map(|j| digit(4 * i + j) << (3 * j)).sum())
        .collect()
}

fn eval_prefix_norm_round(
    classes: &[u16],
    round: usize,
    lookups: &[F],
    first: &[F],
    second: &[F],
    needs_linear: bool,
) -> ([F; 3], Vec<F>) {
    let group_size = 1 << round;
    let folded: Vec<F> = classes
        .chunks_exact(group_size)
        .map(|group| {
            group
                .iter()
                .enumerate()
                .map(|(i, &class)| lookups[4096 * i + usize::from(class)])
                .sum::<F>()
        })
        .collect();
    let mut totals = [F::zero(); 3];
    for (pair, lr) in folded.chunks_exact(2).enumerate() {
        let left = lr[0];
        let delta = lr[1] - left;
        let weight = first[pair % first.len()] * second[pair / first.len()];
        totals[0] += weight * (left.square() + left);
        if needs_linear {
            totals[1] += weight * delta * (left + left + F::one());
        }
        totals[2] += weight * delta.square();
    }
    (totals, folded)
}

fn assert_prover_matches_cpu(
    mut cpu: RelationRangeImageProver<F>,
    mut candidate: RelationRangeImageProver<F>,
    rounds: usize,
    ctx: &str,
) {
    let mut claim = SumcheckKernel::input_claim(&cpu);
    assert_eq!(SumcheckKernel::input_claim(&candidate), claim);
    for round in 0..rounds {
        let expected = cpu.round_polynomial(round, claim).unwrap();
        let actual = candidate.round_polynomial(round, claim).unwrap();
        assert_eq!(actual, expected, "{ctx}, round {round}");
        let challenge = F::from_u64(19 + 3 * round as u64);
        claim = expected.evaluate(challenge);
        cpu.bind_challenge(round, challenge).unwrap();
        candidate.bind_challenge(round, challenge).unwrap();
    }
    assert_eq!(
        candidate.final_w_eval().unwrap(),
        cpu.final_w_eval().unwrap()
    );
    assert_eq!(cpu.expected_final_claim().unwrap(), claim, "{ctx}");
    assert_eq!(candidate.expected_final_claim().unwrap(), claim, "{ctx}");
}

const REFUSE_NORM0: usize = 10;
const REFUSE_NORM3: usize = 11;

fn build_norm_prover(
    live_lanes: usize,
    lane_bits: usize,
    coefficient_bits: usize,
    with_additional: bool,
    factory: Option<PrefixDeviceFactory<F>>,
) -> RelationRangeImageProver<F> {
    let coeffs = 1usize << coefficient_bits;
    let digits: Vec<i8> = (0..live_lanes * coeffs)
        .map(|i| ((i * 11 + (i / 7) * 3 + (i / 4099) * 5) % 8) as i8 - 4)
        .collect();
    let stage1_point: Vec<F> = (0..lane_bits + coefficient_bits)
        .map(|i| F::from_u64(13 + 7 * i as u64))
        .collect();
    let alpha: Vec<F> = (0..coeffs).map(|i| F::from_u64(17 + i as u64)).collect();
    let lanes: Vec<F> = (0..1usize << lane_bits)
        .map(|i| F::from_u64(23 + i as u64))
        .collect();
    let (structured, range_image, relation, evaluation_trace) = if live_lanes <= 16 {
        let (structured, dense) = two_source_linear_terms(live_lanes, coeffs);
        let direct = direct_relation_range_image_evaluation(
            F::from_u64(11),
            &digits,
            &alpha,
            &lanes,
            &dense,
            &Stage2Params {
                stage1_point: &stage1_point,
                b: 8,
                live_lane_count: live_lanes,
                lane_bits,
                coefficient_bits,
            },
        );
        (
            structured,
            direct.range_image,
            direct.relation,
            direct.evaluation_trace,
        )
    } else {
        let source0: Vec<F> = (0..coeffs)
            .map(|i| F::from_u64(101 + 3 * i as u64))
            .collect();
        let source1: Vec<F> = (0..coeffs)
            .map(|i| F::from_u64(211 + 5 * i as u64))
            .collect();
        let eq_low = EqPolynomial::evals(&stage1_point[..coefficient_bits]).unwrap();
        let eq_high = EqPolynomial::evals(&stage1_point[coefficient_bits..]).unwrap();
        let (mut range_image, mut relation, mut eval_trace) = (F::zero(), F::zero(), F::zero());
        let (mut segments, mut terms) = (
            Vec::with_capacity(2 * live_lanes),
            Vec::with_capacity(2 * live_lanes),
        );
        for lane in 0..live_lanes {
            let factors = [
                F::from_u64(307 + 7 * lane as u64),
                F::from_u64(318 + 7 * lane as u64),
            ];
            for (c, &raw) in digits[lane * coeffs..(lane + 1) * coeffs]
                .iter()
                .enumerate()
            {
                let d = F::from_i64(i64::from(raw));
                range_image += eq_low[c] * eq_high[lane] * d * (d + F::one());
                relation += d * alpha[c] * lanes[lane];
                eval_trace += d * (factors[0] * source0[c] + factors[1] * source1[c]);
            }
            for (source_index, factor) in factors.into_iter().enumerate() {
                let start = segments.len();
                segments.push(StructuredLinearSegment {
                    physical_coefficient_start: lane * coeffs,
                    source_coefficient_start: 0,
                    coefficient_count: coeffs,
                });
                terms.push(StructuredLinearTerm {
                    factor,
                    source_index,
                    segment_range: start..segments.len(),
                });
            }
        }
        let structured = PreparedProverLinearTerms::from_structured_weights(
            &StructuredLinearWeights {
                sources: vec![Arc::from(source0.as_slice()), Arc::from(source1.as_slice())],
                segments,
                terms,
                physical_field_len: digits.len(),
            },
            coeffs,
        )
        .unwrap();
        (structured, range_image, relation, eval_trace)
    };

    let domain_len = 1usize << (lane_bits + coefficient_bits);
    let binary_interval = 1000usize..9000usize;
    let binary_point: Vec<F> = (0..lane_bits + coefficient_bits)
        .map(|i| F::from_u64(31 + 5 * i as u64))
        .collect();
    let (additional, additional_claim) = if with_additional {
        let step = ((live_lanes * coeffs + 5000).min(domain_len) - 16) / 3000;
        let mut indices: Vec<usize> = (0..3000)
            .flat_map(|k| [Some(k * step + 12), (k % 3 == 0).then_some(k * step + 13)])
            .flatten()
            .collect();
        indices.sort_unstable();
        indices.dedup();
        let linear_weights: Vec<_> = indices
            .into_iter()
            .enumerate()
            .map(|(k, index)| (index, F::from_u64(41 + k as u64)))
            .collect();
        let digit = |index| {
            digits
                .get(index)
                .copied()
                .map_or_else(F::zero, |raw| F::from_i64(i64::from(raw)))
        };
        let linear_claim: F = linear_weights
            .iter()
            .map(|&(index, weight)| digit(index) * weight)
            .sum();
        let binary_batching = F::from_u64(77);
        let binary_claim: F = binary_interval
            .clone()
            .map(|index| {
                let w = digit(index);
                eq_eval_at_index(&binary_point, index) * w * (w + F::one())
            })
            .sum();
        let spec = AdditionalRelationSpec {
            domain_len,
            linear_weights,
            binary_intervals: std::slice::from_ref(&binary_interval),
            binary_equality_point: &binary_point,
            binary_batching,
        };
        (Some(spec), linear_claim + binary_batching * binary_claim)
    } else {
        (None, F::zero())
    };
    RelationRangeImageProver::new_with_additional_spec(
        RelationRangeImageInput {
            batching_coeff: F::from_u64(11),
            w_evals_compact: packed(&digits),
            stage1_point: &stage1_point,
            range_image_evaluation: range_image,
            basis: 8,
            relation_weights: RelationWeightOracle::QuotientFactored(
                RelationWeightFactorization::new(alpha, lanes).unwrap(),
            ),
            live_lane_count: live_lanes,
            lane_bits,
            coefficient_bits,
            relation_linear_claim: relation + evaluation_trace + additional_claim,
            linear_terms: structured,
            prefix_device: factory,
        },
        additional,
    )
    .unwrap()
}

#[test]
fn round_capacity_refusal_matches_cpu_for_both_prefix_handoffs() {
    for coefficient_bits in [6, 7] {
        for factory in [
            lane_device::host_lane_factory::<REFUSE_NORM0> as PrefixDeviceFactory<F>,
            lane_device::host_lane_factory::<REFUSE_NORM3>,
        ] {
            assert_prover_matches_cpu(
                build_norm_prover(5, 3, coefficient_bits, false, None),
                build_norm_prover(5, 3, coefficient_bits, false, Some(factory)),
                3 + coefficient_bits,
                &format!("coefficient bits {coefficient_bits}"),
            );
        }
    }
}

mod lane_device {
    use super::*;
    use crate::opaque::sumcheck::relation_range_image::prefix_device::LaneRoundTotals;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    const NEVER: usize = 0;
    const REFUSE_ENTER: usize = 1;
    const REFUSE_FIRST_ROUND: usize = 2;
    const REFUSE_FOLD0: usize = 3;
    const REFUSE_FOLD1: usize = 4;
    const REFUSE_GATHER: usize = 5;

    static LOCK: Mutex<()> = Mutex::new(());
    static COUNTERS: [AtomicUsize; 6] = [const { AtomicUsize::new(0) }; 6];
    const BIND: usize = 0;
    const ENTER: usize = 1;
    const ROUND_OK: usize = 2;
    const GATHER_OK: usize = 3;
    const LANE_RB: usize = 4;
    const PLAIN_RB: usize = 5;

    struct HostLane<const MODE: usize> {
        classes: Vec<u16>,
        round: usize,
        witness32: Vec<F>,
        lane_w: Vec<F>,
        lane_q: Vec<F>,
        bound: bool,
        folds: usize,
    }

    fn fold(values: &[F], target: usize, r: F) -> Vec<F> {
        (0..target)
            .map(|i| {
                let a = values.get(2 * i).copied().unwrap_or_else(F::zero);
                let b = values.get(2 * i + 1).copied().unwrap_or_else(F::zero);
                a + r * (b - a)
            })
            .collect()
    }

    impl<const MODE: usize> PrefixDevice<F> for HostLane<MODE> {
        fn norm_round(
            &mut self,
            lookups: &[F],
            first: &[F],
            second: &[F],
            needs_linear: bool,
        ) -> Result<Option<[F; 3]>, AkitaError> {
            if (MODE == REFUSE_NORM0 && self.round == 0)
                || (MODE == REFUSE_NORM3 && self.round == 3)
            {
                return Ok(None);
            }
            let (totals, folded) = eval_prefix_norm_round(
                &self.classes,
                self.round,
                lookups,
                first,
                second,
                needs_linear,
            );
            if self.round == 3 {
                self.witness32 = folded;
            }
            self.round += 1;
            Ok(Some(totals))
        }

        fn into_values(self: Box<Self>, bind: Option<F>) -> Result<Vec<F>, AkitaError> {
            COUNTERS[PLAIN_RB].fetch_add(1, Ordering::SeqCst);
            match bind {
                None if self.bound => Ok(self.lane_w),
                None => Ok(self.witness32),
                Some(r) => Ok(fold(&self.witness32, self.witness32.len() / 2, r)),
            }
        }

        fn bind_last_for_lane(&mut self, challenge: F) -> Result<bool, AkitaError> {
            assert_eq!(self.round, 4);
            self.lane_w = fold(&self.witness32, self.witness32.len() / 2, challenge);
            self.bound = true;
            COUNTERS[BIND].fetch_add(1, Ordering::SeqCst);
            Ok(true)
        }

        fn enter_lane_phase(&mut self, weights: &[F]) -> Result<bool, AkitaError> {
            if MODE == REFUSE_ENTER {
                return Ok(false);
            }
            self.lane_q = weights.to_vec();
            COUNTERS[ENTER].fetch_add(1, Ordering::SeqCst);
            Ok(true)
        }

        fn lane_round(
            &mut self,
            challenge: Option<F>,
            first: &[F],
            second: &[F],
            needs_linear: bool,
        ) -> Result<Option<LaneRoundTotals<F>>, AkitaError> {
            match challenge {
                None if MODE == REFUSE_FIRST_ROUND => return Ok(None),
                Some(_) if MODE == REFUSE_FOLD0 && self.folds == 0 => return Ok(None),
                Some(_) if MODE == REFUSE_FOLD1 && self.folds == 1 => return Ok(None),
                _ => {}
            }
            if let Some(r) = challenge {
                let next_live = self.lane_w.len().div_ceil(2);
                let next_wlen = self.lane_q.len().div_ceil(2).max(2 * next_live.div_ceil(2));
                self.lane_w = fold(&self.lane_w, next_live, r);
                self.lane_q = fold(&self.lane_q, next_wlen, r);
                self.folds += 1;
            }
            let (w, q) = (&self.lane_w, &self.lane_q);
            let mut norm = [F::zero(); 3];
            let mut rel = [F::zero(); 2];
            for i in 0..w.len().div_ceil(2) {
                let w0 = w[2 * i];
                let w1 = w.get(2 * i + 1).copied().unwrap_or_else(F::zero);
                let q0 = q.get(2 * i).copied().unwrap_or_else(F::zero);
                let q1 = q.get(2 * i + 1).copied().unwrap_or_else(F::zero);
                let dw = w1 - w0;
                let eq = first[i % first.len()] * second[i / first.len()];
                norm[0] += eq * (w0 * w0 + w0);
                if needs_linear {
                    norm[1] += eq * (dw * (w0 + w0 + F::one()));
                }
                norm[2] += eq * (dw * dw);
                rel[0] += w1 * q1;
                rel[1] += dw * (q1 - q0);
            }
            COUNTERS[ROUND_OK].fetch_add(1, Ordering::SeqCst);
            Ok(Some((norm, rel)))
        }

        fn lane_live_len(&self) -> usize {
            self.lane_w.len()
        }

        fn gather_lane_witness(
            &mut self,
            indices: &[usize],
            out: &mut Vec<F>,
        ) -> Result<bool, AkitaError> {
            if MODE == REFUSE_GATHER {
                return Ok(false);
            }
            out.clear();
            out.extend(
                indices
                    .iter()
                    .map(|&i| self.lane_w.get(i).copied().unwrap_or_else(F::zero)),
            );
            COUNTERS[GATHER_OK].fetch_add(1, Ordering::SeqCst);
            Ok(true)
        }

        fn into_lane_values(self: Box<Self>) -> Result<(Vec<F>, Vec<F>), AkitaError> {
            COUNTERS[LANE_RB].fetch_add(1, Ordering::SeqCst);
            Ok((self.lane_w, self.lane_q))
        }
    }

    pub(super) fn host_lane_factory<const MODE: usize>(
        backing: PackedDigitsBacking<'_>,
        live: usize,
        _: usize,
    ) -> Result<Option<Box<dyn PrefixDevice<F>>>, AkitaError> {
        Ok(Some(Box::new(HostLane::<MODE> {
            classes: unpack_3bit_quad_classes(backing, live),
            round: 0,
            witness32: Vec::new(),
            lane_w: Vec::new(),
            lane_q: Vec::new(),
            bound: false,
            folds: 0,
        })))
    }

    fn run_case<const MODE: usize>(
        live_lanes: usize,
        lane_bits: usize,
        with_additional: bool,
    ) -> [usize; 6] {
        let _guard = LOCK.lock().unwrap();
        for c in &COUNTERS {
            c.store(0, Ordering::SeqCst);
        }
        assert_prover_matches_cpu(
            build_norm_prover(live_lanes, lane_bits, 6, with_additional, None),
            build_norm_prover(
                live_lanes,
                lane_bits,
                6,
                with_additional,
                Some(host_lane_factory::<MODE>),
            ),
            lane_bits + 6,
            &format!("mode {MODE}, additional {with_additional}"),
        );
        std::array::from_fn(|i| COUNTERS[i].load(Ordering::SeqCst))
    }

    #[test]
    fn lane_device_refusal_routes_and_additional_terms_match_cpu() {
        let (live, bits) = ((1usize << 17) + 1027, 18);
        assert_eq!(run_case::<NEVER>(live, bits, false), [1, 1, 3, 0, 1, 0]);
        assert_eq!(
            run_case::<REFUSE_ENTER>(live, bits, false),
            [1, 0, 0, 0, 0, 1]
        );
        assert_eq!(
            run_case::<REFUSE_FIRST_ROUND>(live, bits, false),
            [1, 1, 0, 0, 1, 0]
        );
        let c = run_case::<REFUSE_FOLD0>(live, bits, false);
        assert_eq!((c[ROUND_OK], c[LANE_RB]), (1, 1));
        let c = run_case::<REFUSE_FOLD1>(live, bits, false);
        assert_eq!((c[ROUND_OK], c[LANE_RB]), (2, 1));

        let c = run_case::<NEVER>(live, bits, true);
        assert_eq!((c[BIND], c[ENTER], c[ROUND_OK]), (1, 1, 3));
        assert!(c[GATHER_OK] >= 2);
        let c = run_case::<REFUSE_GATHER>(live, bits, true);
        assert_eq!((c[BIND], c[ENTER], c[GATHER_OK], c[LANE_RB]), (1, 1, 0, 1));
        let c = run_case::<REFUSE_FOLD0>(live, bits, true);
        assert_eq!((c[ROUND_OK], c[LANE_RB]), (1, 1));

        assert_eq!(run_case::<NEVER>(1usize << 18, 18, false)[ROUND_OK], 3);
        let c = run_case::<REFUSE_FOLD1>(1usize << 18, 18, true);
        assert_eq!((c[ROUND_OK], c[LANE_RB]), (2, 1));
    }
}
