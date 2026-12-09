//! Optional device acceleration hook for dense `Fp128` `decompose_fold`.

use akita_challenges::SparseChallenge;
use akita_error::AkitaError;
use jolt_field::Prime128Offset6A23801F;
use std::any::Any;
use std::fmt::Debug;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

/// Input view for device-accelerated `DensePoly::decompose_fold` over `Fp128`.
pub struct DenseDecomposeFoldInput<'a> {
    pub coeffs: &'a [Prime128Offset6A23801F],
    /// Optional device-handle cache tied exclusively to `coeffs` and dropped before `coeffs` is freed.
    pub device_cache: Option<&'a OnceLock<Box<dyn Any + Send + Sync>>>,
    pub live_ring_elems: usize,
    pub ring_d: usize,
    pub positions_per_block: usize,
    pub num_digits: usize,
    pub log_basis: u32,
    pub challenges: &'a [SparseChallenge],
    pub chunk_ranges: &'a [Range<usize>],
}

/// Optional prover-only device accelerator for dense `Fp128` `decompose_fold`.
/// Returning `None` declines to the CPU kernel.
pub trait DecomposeFoldDevice: Debug + Send + Sync {
    /// # Safety
    /// If `input.device_cache` is `Some`, it must belong exclusively to `input.coeffs`
    /// and drop strictly before `input.coeffs` is mutated or freed.
    unsafe fn dense_fp128_decompose_fold(
        &self,
        input: &DenseDecomposeFoldInput<'_>,
        out_chunks: &mut [&mut [i32]],
    ) -> Option<Result<(), AkitaError>>;
}

/// Set once by a process that provides a device accelerator for `decompose_fold`.
pub static DECOMPOSE_FOLD_DEVICE: OnceLock<Arc<dyn DecomposeFoldDevice>> = OnceLock::new();
