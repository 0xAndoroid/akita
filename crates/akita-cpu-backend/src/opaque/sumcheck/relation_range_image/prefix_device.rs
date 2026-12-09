use crate::sources::packed_digits::PackedDigitsBacking;
use akita_error::AkitaError;

#[derive(Clone, Copy, Debug)]
pub struct PrefixSourceSegment<E> {
    pub factor: E,
    pub target_lane_start: u32,
    pub source_block_start: u32,
    pub lane_count: u32,
}

pub struct PrefixScanOutput<E> {
    pub norm_grid: [E; 9],
    pub alpha_mass: Vec<E>,
    pub source_mass: Vec<E>,
}

pub type LaneRoundTotals<E> = ([E; 3], [E; 2]);

pub trait PrefixDevice<E>: Send + Sync {
    fn initial_scan(
        &mut self,
        _lane_weights: &[E],
        _source_segments: &[PrefixSourceSegment<E>],
        _source_block_count: usize,
        _eq_low: &[E],
        _eq_high: &[E],
        _tau2: E,
    ) -> Result<Option<PrefixScanOutput<E>>, AkitaError> {
        Ok(None)
    }

    fn norm_round(
        &mut self,
        lookups: &[E],
        first: &[E],
        second: &[E],
        needs_linear: bool,
    ) -> Result<Option<[E; 3]>, AkitaError>;

    fn into_values(self: Box<Self>, bind: Option<E>) -> Result<Vec<E>, AkitaError>;

    fn bind_last_for_lane(&mut self, _challenge: E) -> Result<bool, AkitaError> {
        Ok(false)
    }

    fn enter_lane_phase(&mut self, _weights: &[E]) -> Result<bool, AkitaError> {
        Ok(false)
    }

    fn lane_round(
        &mut self,
        _challenge: Option<E>,
        _first: &[E],
        _second: &[E],
        _needs_linear: bool,
    ) -> Result<Option<LaneRoundTotals<E>>, AkitaError> {
        Ok(None)
    }

    fn lane_live_len(&self) -> usize {
        0
    }

    fn gather_lane_witness(
        &mut self,
        _indices: &[usize],
        _out: &mut Vec<E>,
    ) -> Result<bool, AkitaError> {
        Ok(false)
    }

    fn into_lane_values(self: Box<Self>) -> Result<(Vec<E>, Vec<E>), AkitaError> {
        Err(AkitaError::Internal(
            "prefix device does not support lane-phase readback".into(),
        ))
    }
}

pub type PrefixDeviceFactory<E> = fn(
    backing: PackedDigitsBacking<'_>,
    live_digits: usize,
    coefficient_bits: usize,
) -> Result<Option<Box<dyn PrefixDevice<E>>>, AkitaError>;
