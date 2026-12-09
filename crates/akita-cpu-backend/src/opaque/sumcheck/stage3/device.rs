use akita_error::AkitaError;
use jolt_field::Prime128Offset6A23801F;
use std::any::Any;
use std::fmt::Debug;
use std::sync::{Arc, OnceLock};

/// Borrowed input for Stage-3 coefficient contraction (`v^T * S`) on an external device.
pub struct Stage3ContractCoeffsInput<'a> {
    pub setup_coeffs: &'a [Prime128Offset6A23801F],
    pub device_cache: Option<&'a OnceLock<Box<dyn Any + Send + Sync>>>,
    pub coefficient_len: usize,
    pub required_rows: usize,
    pub index_weights: &'a [Prime128Offset6A23801F],
}

/// Borrowed input for Stage-3 index contraction (`S * eq`) on an external device.
pub struct Stage3ContractIndicesInput<'a> {
    pub setup_coeffs: &'a [Prime128Offset6A23801F],
    pub device_cache: Option<&'a OnceLock<Box<dyn Any + Send + Sync>>>,
    pub coefficient_len: usize,
    pub rows: usize,
    pub coefficient_eq: &'a [Prime128Offset6A23801F],
}

/// External device backend for Stage-3 setup-matrix contractions; `None` falls back to CPU.
pub trait Stage3SetupDevice: Send + Sync + Debug {
    /// Computes `out[c] = sum_{r < required_rows} index_weights[r] * setup_coeffs[r * coefficient_len + c]`.
    ///
    /// # Safety
    /// When `input.device_cache` is `Some`, it must belong exclusively to the immutable
    /// backing allocation of `input.setup_coeffs` and drop strictly before it is mutated or freed.
    unsafe fn contract_coefficients(
        &self,
        input: &Stage3ContractCoeffsInput<'_>,
    ) -> Option<Result<Vec<Prime128Offset6A23801F>, AkitaError>>;

    /// Computes `out[r] = sum_{c < coefficient_len} coefficient_eq[c] * setup_coeffs[r * coefficient_len + c]`.
    ///
    /// # Safety
    /// When `input.device_cache` is `Some`, it must belong exclusively to the immutable
    /// backing allocation of `input.setup_coeffs` and drop strictly before it is mutated or freed.
    unsafe fn contract_indices(
        &self,
        input: &Stage3ContractIndicesInput<'_>,
    ) -> Option<Result<Vec<Prime128Offset6A23801F>, AkitaError>>;
}

pub static STAGE3_SETUP_DEVICE: OnceLock<Arc<dyn Stage3SetupDevice>> = OnceLock::new();
