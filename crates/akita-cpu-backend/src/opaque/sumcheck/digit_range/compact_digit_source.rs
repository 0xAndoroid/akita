use akita_error::AkitaError;
use akita_params::{DigitRangePlan, FlatBooleanDomain};
use jolt_field::{solinas::parallel::*, Field, Ring};
use std::sync::Arc;

use crate::sources::packed_digits::PackedSignedDigits;

/// Collision class of one balanced digit under `digit * (digit + 1)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct RangeImageClass(pub(super) u8);

impl RangeImageClass {
    #[cfg(test)]
    pub(super) const PADDING: Self = Self(0);

    /// Derive the range-image class from a digit emitted by ring-switch decomposition.
    #[cfg(test)]
    #[inline(always)]
    pub(super) fn from_balanced_digit(digit: i8, class_count: usize) -> Self {
        let class = if digit >= 0 {
            digit as u8
        } else {
            (-i16::from(digit) - 1) as u8
        };
        debug_assert!(usize::from(class) < class_count);
        Self(class)
    }

    #[inline(always)]
    #[cfg(test)]
    pub(super) fn index(self) -> usize {
        usize::from(self.0)
    }

    #[inline(always)]
    pub(super) fn range_image<E: Field + Ring>(self) -> E {
        let class = i64::from(self.0);
        E::from_i64(class * (class + 1))
    }
}

/// Shared compact digits plus their checked flat-domain layout.
///
/// Ring-switch decomposition owns the balanced-digit invariant. This type checks only
/// layout and derives range-image classes without rescanning honest-prover digits.
#[derive(Clone)]
pub(crate) struct CompactDigitSource {
    digits: PackedSignedDigits,
    ordered_range_class_pairs: Arc<[u16]>,
    domain: FlatBooleanDomain,
    class_count: u8,
}

impl CompactDigitSource {
    pub(super) fn new(
        digits: PackedSignedDigits,
        domain: FlatBooleanDomain,
        plan: DigitRangePlan,
    ) -> Result<Self, AkitaError> {
        if digits.len() != domain.live_len() {
            return Err(AkitaError::InvalidSize {
                expected: domain.live_len(),
                actual: digits.len(),
            });
        }
        // DigitRangePlan admits log bases 2..=6, so the class count is 2..=32.
        let class_count = 1u8 << (plan.log_basis() - 1);
        let ordered_range_class_pairs = if !plan.product_stage_arities().is_empty() {
            Self::ordered_range_class_pairs(&digits, class_count)
        } else {
            Arc::from([])
        };
        Ok(Self {
            digits,
            ordered_range_class_pairs,
            domain,
            class_count,
        })
    }

    /// Prepare the ordered class pairs consumed by the class-indexed leaf.
    ///
    /// Low-basis L-infinity routes use the direct leaf and deliberately avoid
    /// this allocation. A physical L2 proof uses the class-indexed fused leaf
    /// even when the range plan has no product-prefix stage, so it requests the
    /// same pairs explicitly before entering that leaf.
    pub(super) fn prepare_class_indexed_leaf(&mut self) {
        if self.ordered_range_class_pairs.is_empty() && !self.digits.is_empty() {
            self.ordered_range_class_pairs =
                Self::ordered_range_class_pairs(&self.digits, self.class_count);
        }
    }

    fn ordered_range_class_pairs(digits: &PackedSignedDigits, class_count: u8) -> Arc<[u16]> {
        use crate::opaque::sumcheck::{assume_initialized_fold_output, uninitialized_fold_output};
        use std::mem::MaybeUninit;

        /// Pairs per parallel task: large enough to outweigh Rayon dispatch while
        /// keeping L3-L6 class-pair extraction well-balanced across workers.
        const TASK_PAIRS: usize = 1 << 13;
        const CHUNK_PAIRS: usize = 256;
        let view = digits.view();
        let len = view.len();
        let pair_count = len.div_ceil(2);
        if pair_count == 0 {
            return Arc::from([]);
        }
        let stride = u16::from(class_count);
        let fill_chunk = |pair_start: usize, out: &mut [MaybeUninit<u16>]| {
            let mut decoded = [0i8; CHUNK_PAIRS * 2];
            let mut offset = 0usize;
            while offset < out.len() {
                let chunk_pairs = (out.len() - offset).min(CHUNK_PAIRS);
                let first_digit = 2 * (pair_start + offset);
                let avail = len.saturating_sub(first_digit).min(2 * chunk_pairs);
                if avail > 0 {
                    view.decode_range(first_digit, &mut decoded[..avail])
                        .expect("a task's digits lie inside the witness");
                }
                if avail < 2 * chunk_pairs {
                    decoded[avail..2 * chunk_pairs].fill(0);
                }
                for k in 0..chunk_pairs {
                    let dl = decoded[2 * k];
                    let dr = decoded[2 * k + 1];
                    // For signed i8: non-negative -> d, negative -> (-d - 1) = !d = d ^ -1.
                    let left = (dl ^ (dl >> 7)) as u8;
                    let right = (dr ^ (dr >> 7)) as u8;
                    debug_assert!(left < class_count && right < class_count);
                    out[offset + k].write(u16::from(left) * stride + u16::from(right));
                }
                offset += chunk_pairs;
            }
        };

        let mut pairs = uninitialized_fold_output::<u16>(pair_count);
        if pair_count < 2 * TASK_PAIRS {
            fill_chunk(0, &mut pairs);
        } else {
            cfg_chunks_mut!(pairs, TASK_PAIRS)
                .enumerate()
                .for_each(|(task, chunk)| fill_chunk(task * TASK_PAIRS, chunk));
        }
        // SAFETY: `fill_chunk` writes every slot in `0..chunk.len()` for every chunk
        // partitioning `0..pair_count`.
        let pairs = unsafe { assume_initialized_fold_output(pairs) };
        Arc::from(pairs)
    }

    pub(super) fn digits(&self) -> PackedSignedDigits {
        self.digits.clone()
    }

    pub(super) fn live_len(&self) -> usize {
        self.digits.len()
    }

    pub(super) fn domain_len(&self) -> usize {
        self.domain.domain_len()
    }

    pub(super) fn class_count(&self) -> usize {
        usize::from(self.class_count)
    }

    pub(super) fn classes(&self) -> std::ops::Range<u8> {
        0..self.class_count
    }

    pub(super) fn pair_count(&self) -> usize {
        self.ordered_range_class_pairs.len()
    }

    pub(super) fn quartet_count(&self) -> usize {
        self.pair_count().div_ceil(2)
    }

    #[inline(always)]
    pub(super) fn ordered_pair_index(&self, pair_index: usize) -> usize {
        usize::from(self.ordered_range_class_pairs[pair_index])
    }

    #[inline(always)]
    pub(super) fn ordered_pair_indices_for_quartet(&self, quartet_index: usize) -> (usize, usize) {
        let first_pair_index = 2 * quartet_index;
        let first = usize::from(self.ordered_range_class_pairs[first_pair_index]);
        let second = self
            .ordered_range_class_pairs
            .get(first_pair_index + 1)
            .copied()
            .map(usize::from)
            .unwrap_or(0);
        (first, second)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_symmetry_maps_to_one_range_class() {
        for basis in [4, 8, 16, 32, 64] {
            let class_count = basis / 2;
            for class in 0..class_count {
                let positive = i8::try_from(class).unwrap();
                let negative = -positive - 1;
                assert_eq!(
                    RangeImageClass::from_balanced_digit(positive, class_count),
                    RangeImageClass::from_balanced_digit(negative, class_count)
                );
            }
        }
    }

    #[test]
    fn compact_ordered_pairs_include_odd_prefix_padding() {
        let digits = PackedSignedDigits::from_i8_digits_auto(vec![0, -2, 3]);
        let source = CompactDigitSource::new(
            digits,
            FlatBooleanDomain::new(3, 2).unwrap(),
            DigitRangePlan::new(16).unwrap(),
        )
        .unwrap();
        assert_eq!(source.pair_count(), 2);
        assert_eq!(source.ordered_pair_index(0), 1);
        assert_eq!(source.ordered_pair_index(1), 3 * source.class_count());
    }

    #[test]
    fn low_basis_source_prepares_pairs_for_the_fused_l2_leaf_on_demand() {
        let digits = PackedSignedDigits::from_i8_digits_auto(vec![0, -2, 3]);
        let mut source = CompactDigitSource::new(
            digits,
            FlatBooleanDomain::new(3, 2).unwrap(),
            DigitRangePlan::new(8).unwrap(),
        )
        .unwrap();
        assert_eq!(source.pair_count(), 0);

        source.prepare_class_indexed_leaf();

        assert_eq!(source.pair_count(), 2);
        assert_eq!(source.ordered_pair_index(0), 1);
        assert_eq!(source.ordered_pair_index(1), 3 * source.class_count());
    }

    #[test]
    fn ordered_range_class_pairs_matches_reference_across_tile_boundaries() {
        let class_count = 8u8;
        let class_of =
            |digit: i8| RangeImageClass::from_balanced_digit(digit, usize::from(class_count)).0;
        // Cover empty, singleton, odd/even, and multi-tile boundaries around
        // 2 * SINGLE_ROW_TILE_PAIRS (2048) and 2 * TASK_PAIRS (32768).
        for len in [0usize, 1, 2, 3, 2047, 2048, 2049, 32767, 32768, 32769] {
            let raw: Vec<i8> = (0..len)
                .map(|i| ((i as i32 * 7 + 3) % 16 - 8) as i8)
                .collect();
            let digits = PackedSignedDigits::from_i8_digits_auto(raw.clone());
            let actual = CompactDigitSource::ordered_range_class_pairs(&digits, class_count);
            let expected: Vec<u16> = (0..len.div_ceil(2))
                .map(|pair| {
                    let left = class_of(raw[2 * pair]);
                    let right = raw
                        .get(2 * pair + 1)
                        .copied()
                        .map_or(RangeImageClass::PADDING.0, class_of);
                    u16::from(left) * u16::from(class_count) + u16::from(right)
                })
                .collect();
            assert_eq!(
                actual.as_ref(),
                expected.as_slice(),
                "mismatch at len={len}"
            );
        }
    }
}
