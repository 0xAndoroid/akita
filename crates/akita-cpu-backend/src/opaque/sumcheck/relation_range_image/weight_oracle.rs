//! Typed relation-weight states at the ring-switch and Stage-2 boundaries.

use crate::opaque::relation_weights::RelationWeightFactorization;
use akita_error::AkitaError;
use jolt_field::Field;

/// Complete padded relation weights for a quotient-free Stage-2 instance.
pub(crate) struct DenseRelationWeights<E: Field> {
    evaluations: Vec<E>,
    dense_scratch: Vec<E>,
    witness_scratch: Vec<E>,
    live_len: usize,
}

impl<E: Field> DenseRelationWeights<E> {
    pub(crate) fn new(evaluations: Vec<E>, live_len: usize) -> Result<Self, AkitaError> {
        if evaluations.is_empty()
            || !evaluations.len().is_power_of_two()
            || live_len == 0
            || live_len > evaluations.len()
        {
            return Err(AkitaError::Internal(format!(
                "dense relation table shape or live length: expected {}, actual {live_len}",
                evaluations.len(),
            )));
        }
        Ok(Self {
            evaluations,
            dense_scratch: Vec::new(),
            witness_scratch: Vec::new(),
            live_len,
        })
    }

    pub(crate) fn evaluations(&self) -> &[E] {
        &self.evaluations
    }

    pub(crate) fn evaluations_mut(&mut self) -> &mut [E] {
        &mut self.evaluations
    }

    /// Borrow the active dense table together with reusable ping-pong scratch
    /// buffers sized to hold at least `next_w_len` and `next_dense_len` entries.
    pub(crate) fn prepare_fold_buffers(
        &mut self,
        next_w_len: usize,
        next_dense_len: usize,
    ) -> (&[E], &mut Vec<E>, &mut Vec<E>) {
        self.witness_scratch.clear();
        if self.witness_scratch.capacity() < next_w_len {
            self.witness_scratch.reserve_exact(next_w_len);
        }
        self.dense_scratch.clear();
        if self.dense_scratch.capacity() < next_dense_len {
            self.dense_scratch.reserve_exact(next_dense_len);
        }
        (
            &self.evaluations,
            &mut self.witness_scratch,
            &mut self.dense_scratch,
        )
    }

    /// Commit a fold written into `dense_scratch` by swapping it into `evaluations`,
    /// retaining the previous buffer as scratch for the next round.
    pub(crate) fn commit_dense_scratch_fold(&mut self, next_len: usize) {
        debug_assert_eq!(next_len, self.evaluations.len().div_ceil(2));
        debug_assert_eq!(self.dense_scratch.len(), next_len);
        std::mem::swap(&mut self.evaluations, &mut self.dense_scratch);
        self.live_len = self.live_len.div_ceil(2);
    }

    /// Swap a folded witness written into `witness_scratch` into `target`, retaining
    /// the previous witness buffer as scratch for the next round.
    pub(crate) fn swap_witness_scratch(&mut self, target: &mut Vec<E>) {
        std::mem::swap(target, &mut self.witness_scratch);
    }

    pub(crate) fn finish_in_place_fold(&mut self, next_len: usize) {
        debug_assert_eq!(next_len, self.evaluations.len().div_ceil(2));
        self.evaluations.truncate(next_len);
        self.live_len = self.live_len.div_ceil(2);
    }

    pub(crate) fn take_lane_buffers(&mut self) -> (Vec<E>, Vec<E>, Vec<E>) {
        (
            std::mem::take(&mut self.evaluations),
            std::mem::take(&mut self.witness_scratch),
            std::mem::take(&mut self.dense_scratch),
        )
    }

    pub(crate) const fn live_len(&self) -> usize {
        self.live_len
    }

    pub(crate) fn terminal_weight(&self) -> Result<E, AkitaError> {
        if self.live_len == 1 {
            if let [weight] = self.evaluations.as_slice() {
                return Ok(*weight);
            }
        }
        Err(AkitaError::Internal(
            "terminal dense relation weights are not fully folded".into(),
        ))
    }
}

/// Canonical primary relation-weight state owned and folded by Stage 2.
pub(crate) enum RelationWeightOracle<E: Field> {
    QuotientFactored(RelationWeightFactorization<E>),
    ReducedDense(DenseRelationWeights<E>),
}
