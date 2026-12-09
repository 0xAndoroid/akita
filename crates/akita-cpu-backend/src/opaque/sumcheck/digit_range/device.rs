use super::range_poly::OctetClassTerms;
use crate::sources::packed_digits::PackedDigitsBacking;
use akita_error::AkitaError;

pub(super) const LAST_DEVICE_ROUND: usize = 11;
pub(super) const HOST_TAIL_ENTRIES: usize = 1 << 16;

pub struct RangePrefixWeights<E> {
    pub octet_pair_class_weights: Vec<[E; 2]>,
    pub octet_class_weights: Vec<E>,
    pub quad_class_weights: Vec<E>,
}

pub enum RangeDeviceRound<'a, E> {
    Octets(&'a [OctetClassTerms<E>]),
    Materialize { values: &'a [E], challenge: E },
    Bind(E),
}

pub type ResidentPrefixWeights<E> = (Vec<E>, Vec<[E; 2]>);

/// Basis-8 tail device with a single owner for the current packed or folded table.
/// Every optional method returns `Ok(None)` on capacity refusal without mutating state.
pub trait RangeDevice<E>: Send + Sync {
    fn initial_prefix_weights(
        &mut self,
        _e_first: &[E],
        _e_second: &[E],
        _tau3: E,
        _tau2: E,
    ) -> Result<Option<RangePrefixWeights<E>>, AkitaError> {
        Ok(None)
    }

    fn init_resident_prefix(
        &mut self,
        _e_first: &[E],
        _e_second: &[E],
        _tau3: E,
        _tau2: E,
    ) -> Result<Option<Vec<E>>, AkitaError> {
        Ok(None)
    }

    fn round2_from_quads(&mut self, _quad_values: &[E]) -> Result<Option<[E; 4]>, AkitaError> {
        Ok(None)
    }

    fn round3_from_quads(
        &mut self,
        _quad_values: &[E],
        _r2: E,
        _eq_first: &[E],
        _eq_second: &[E],
    ) -> Result<Option<[E; 4]>, AkitaError> {
        Ok(None)
    }

    fn materialize_resident(
        &mut self,
        _challenge: E,
        _eq_first: &[E],
        _eq_second: &[E],
    ) -> Result<Option<[E; 4]>, AkitaError> {
        Ok(None)
    }

    fn export_resident_prefix_weights(
        &mut self,
    ) -> Result<Option<ResidentPrefixWeights<E>>, AkitaError> {
        Ok(None)
    }

    fn round(
        &mut self,
        input: RangeDeviceRound<'_, E>,
        eq_first: &[E],
        eq_second: &[E],
    ) -> Result<Option<[E; 4]>, AkitaError>;

    fn live_entries(&self) -> usize;

    fn into_values(self: Box<Self>) -> Result<Vec<E>, AkitaError>;
}

pub type RangeDeviceFactory<E> = fn(
    backing: PackedDigitsBacking<'_>,
    live_digits: usize,
) -> Result<Option<Box<dyn RangeDevice<E>>>, AkitaError>;
