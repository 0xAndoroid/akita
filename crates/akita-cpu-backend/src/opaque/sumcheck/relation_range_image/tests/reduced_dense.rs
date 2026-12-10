use super::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

#[test]
fn expected_final_claim_rejects_unfinished_prover_without_panicking() {
    let stage1_point = [F::from_u64(3), F::from_u64(5)];
    let prover = new_stage2_test_prover(
        F::one(),
        vec![0, 1],
        vec![F::one(); 2],
        vec![F::one(); 2],
        Stage2Params {
            stage1_point: &stage1_point,
            b: 4,
            live_lane_count: 1,
            lane_bits: 1,
            coefficient_bits: 1,
        },
    );

    let result = catch_unwind(AssertUnwindSafe(|| prover.expected_final_claim()));
    assert!(matches!(result, Ok(Err(AkitaError::Internal(message)))
        if message == "final witness remained compact after final fold"));
}

#[test]
fn reduced_dense_oracle_matches_factored_stage2_across_all_rounds() {
    let witness = (0..5 * 4).map(|i| ((i * 5 + 3) % 8) as i8 - 4).collect();
    let challenges: Vec<F> = (0..5).map(|r| F::from_u64(71 + r as u64)).collect();
    assert_reduced_dense_matches_factored(3, 2, 5, F::from_u64(53), witness, &challenges);
}

fn assert_reduced_dense_matches_factored(
    lane_bits: usize,
    coefficient_bits: usize,
    live_lane_count: usize,
    batching: F,
    witness: Vec<i8>,
    challenges: &[F],
) {
    let coeff_count = 1usize << coefficient_bits;
    let lane_capacity = 1usize << lane_bits;
    let stage1_point = (0..lane_bits + coefficient_bits)
        .map(|index| F::from_u64(13 + 5 * index as u64))
        .collect::<Vec<_>>();
    let common = (0..coeff_count)
        .map(|index| F::from_u64(31 + 3 * index as u64))
        .collect::<Vec<_>>();
    let lanes = (0..lane_capacity)
        .map(|index| F::from_u64(47 + 7 * index as u64))
        .collect::<Vec<_>>();
    let params = Stage2Params {
        stage1_point: &stage1_point,
        b: 8,
        live_lane_count,
        lane_bits,
        coefficient_bits,
    };
    let mut factored = new_stage2_test_prover(
        batching,
        witness.clone(),
        common.clone(),
        lanes.clone(),
        params,
    );
    let direct = direct_relation_range_image_evaluation(
        batching,
        &witness,
        &common,
        &lanes,
        &vec![F::zero(); witness.len()],
        &params,
    );
    let mut dense_weights = vec![F::zero(); lane_capacity * coeff_count];
    for lane in 0..lane_capacity {
        for coefficient in 0..coeff_count {
            dense_weights[lane * coeff_count + coefficient] = common[coefficient] * lanes[lane];
        }
    }
    let mut dense = RelationRangeImageProver::new(
        batching,
        packed(&witness),
        &stage1_point,
        direct.range_image,
        8,
        RelationWeightOracle::ReducedDense(
            DenseRelationWeights::new(dense_weights, witness.len()).unwrap(),
        ),
        live_lane_count,
        lane_bits,
        coefficient_bits,
        direct.relation,
        PreparedProverLinearTerms::zero(live_lane_count, coeff_count),
        None,
        None,
    )
    .unwrap();

    let mut claim = factored.input_claim();
    assert_eq!(claim, dense.input_claim());
    for (round, &challenge) in challenges.iter().enumerate() {
        let factored_poly = factored.compute_round_univariate(round, claim);
        let dense_poly = dense.compute_round_univariate(round, claim);
        assert_eq!(dense_poly, factored_poly, "round {round}");
        claim = factored_poly.evaluate(challenge);
        factored.ingest_challenge(round, challenge);
        dense.ingest_challenge(round, challenge);
    }
    assert_eq!(
        dense.final_w_eval().unwrap(),
        factored.final_w_eval().unwrap()
    );
    assert_eq!(dense.expected_final_claim().unwrap(), claim);
    assert_eq!(factored.expected_final_claim().unwrap(), claim);
}

#[test]
fn reduced_dense_oracle_rejects_a_live_domain_that_disagrees_with_the_witness() {
    let lane_bits = 2;
    let coefficient_bits = 2;
    let live_lane_count = 3;
    let coeff_count = 1usize << coefficient_bits;
    let domain_len = (1usize << lane_bits) * coeff_count;
    let witness_len = live_lane_count * coeff_count;
    let stage1_point = vec![F::from_u64(3); lane_bits + coefficient_bits];
    let result = RelationRangeImageProver::new(
        F::one(),
        packed(&vec![0; witness_len]),
        &stage1_point,
        F::zero(),
        4,
        RelationWeightOracle::ReducedDense(
            DenseRelationWeights::new(vec![F::zero(); domain_len], witness_len - 1).unwrap(),
        ),
        live_lane_count,
        lane_bits,
        coefficient_bits,
        F::zero(),
        PreparedProverLinearTerms::zero(live_lane_count, coeff_count),
        None,
        None,
    );
    assert!(matches!(
        result,
        Err(AkitaError::Internal(message)) if message == format!(
            "stage-2 dense relation live length: expected {witness_len}, actual {}",
            witness_len - 1,
        )
    ));
}

#[test]
fn reduced_dense_fused_and_compact_materialize_match_oracle() {
    let witness = (0..769 * 64)
        .map(|i| match i % 5 {
            0 => -4i8,
            1 => 3,
            2 => 0,
            3 => -1,
            _ => ((i * 7 + 1) % 8) as i8 - 4,
        })
        .collect();
    let challenges = [
        F::zero(),
        F::one(),
        -F::one(),
        F::from_u64(97),
        F::zero(),
        -F::one(),
        F::one(),
        F::from_u64(131),
        F::from_u64(137),
        F::zero(),
        F::one(),
        -F::one(),
        F::from_u64(149),
        F::from_u64(151),
        F::from_u64(157),
        F::from_u64(163),
    ];
    assert_reduced_dense_matches_factored(10, 6, 769, F::from_u64(59), witness, &challenges);

    for len in [0usize, 1, 2, 3, 255, 256, 257, 8191, 8192, 8193, 10001] {
        let digits: Vec<i8> = (0..len)
            .map(|i| match i % 4 {
                0 => -4,
                1 => 3,
                2 => 0,
                _ => ((i * 11 + 3) % 8) as i8 - 4,
            })
            .collect();
        let packed_digits = PackedSignedDigits::from_i8_digits_auto(digits.clone());
        for r in [F::zero(), F::one(), -F::one(), F::from_u64(73)] {
            let lut = RelationRoundState::<F>::build_compact_w_fold_lut(packed_digits.view(), r);
            let actual =
                RelationRoundState::<F>::materialize_compact_witness(packed_digits.view(), &lut);
            let expected: Vec<F> = (0..len.div_ceil(2))
                .map(|j| {
                    let w0 = F::from_i64(i64::from(digits[2 * j]));
                    let w1 = digits
                        .get(2 * j + 1)
                        .copied()
                        .map_or_else(F::zero, |d| F::from_i64(i64::from(d)));
                    w0 + r * (w1 - w0)
                })
                .collect();
            assert_eq!(actual, expected, "len={len}");
        }
    }
}
