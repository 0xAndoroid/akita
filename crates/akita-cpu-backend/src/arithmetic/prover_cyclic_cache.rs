//! Prover-only page-aligned cyclic CRT-NTT cache for shared setup matrices.

use crate::page_aligned::PageAlignedBuffer;
use akita_algebra::ntt::tables::{Q128_NUM_PRIMES, Q32_NUM_PRIMES, Q64_NUM_PRIMES};
use akita_algebra::{CrtNttParamSet, CyclotomicCrtNtt};
use akita_error::AkitaError;
use akita_params::RingMatrixView;
use akita_types::{
    crt_profile_selectable, select_crt_ntt_params, unselectable_crt_profile_error, CrtNttProfile,
    PreparedNttCache, ProtocolCrtNttParams,
};
use jolt_field::{CanonicalEncoding, Field};
use std::any::Any;
use std::mem::size_of_val;
use std::sync::OnceLock;

/// Prover-only cyclic NTT matrix storage with page-aligned backing for zero-copy
/// device mapping.
#[derive(Debug)]
pub(crate) enum ProverCyclicNttCache<const D: usize> {
    Q32 {
        params: CrtNttParamSet<i32, Q32_NUM_PRIMES, D>,
        cyclic: ProverCyclicRows<CyclotomicCrtNtt<i32, Q32_NUM_PRIMES, D>>,
    },
    Q64 {
        params: CrtNttParamSet<i32, Q64_NUM_PRIMES, D>,
        cyclic: ProverCyclicRows<CyclotomicCrtNtt<i32, Q64_NUM_PRIMES, D>>,
    },
    Q128 {
        params: CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
        cyclic: ProverCyclicRows<CyclotomicCrtNtt<i32, Q128_NUM_PRIMES, D>>,
    },
}

#[derive(Debug)]
pub(crate) enum ProverCyclicRows<T> {
    Owned(Vec<T>),
    PageAligned(PageAlignedBuffer<T>),
}

impl<T: Send> ProverCyclicRows<T> {
    fn from_par_map<S: Sync>(src: &[S], f: impl Fn(&S) -> T + Send + Sync) -> Self {
        if let Some(aligned) = PageAlignedBuffer::from_par_map(src, &f) {
            Self::PageAligned(aligned)
        } else {
            #[cfg(feature = "parallel")]
            use jolt_field::solinas::parallel::*;
            Self::Owned(jolt_field::cfg_iter!(src).map(f).collect())
        }
    }
}

impl<T> ProverCyclicRows<T> {
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::PageAligned(rows) => rows,
        }
    }

    const fn backing_bytes(&self) -> Option<usize> {
        match self {
            Self::Owned(_) => None,
            Self::PageAligned(rows) => Some(rows.backing_bytes()),
        }
    }

    fn device_cache(&self) -> Option<&OnceLock<Box<dyn Any + Send + Sync>>> {
        match self {
            Self::Owned(_) => None,
            Self::PageAligned(rows) => Some(rows.device_cache()),
        }
    }
}

pub(crate) struct CyclicNttBaseView<'a, const K: usize, const D: usize> {
    pub(crate) cyclic: &'a [CyclotomicCrtNtt<i32, K, D>],
    pub(crate) backing_bytes: Option<usize>,
    pub(crate) device_cache: Option<&'a OnceLock<Box<dyn Any + Send + Sync>>>,
    pub(crate) params: &'a CrtNttParamSet<i32, K, D>,
}

#[derive(Clone, Copy)]
enum CyclicNttSlotInner<'a, const D: usize> {
    Prepared(&'a PreparedNttCache<D>),
    Prover(&'a ProverCyclicNttCache<D>),
}

/// Borrowed cyclic NTT matrix from either the prover's page-aligned cache or a
/// standalone [`PreparedNttCache`] (used in unit tests).
#[derive(Clone, Copy)]
pub struct CyclicNttSlot<'a, const D: usize>(CyclicNttSlotInner<'a, D>);

impl<'a, const D: usize> From<&'a PreparedNttCache<D>> for CyclicNttSlot<'a, D> {
    fn from(cache: &'a PreparedNttCache<D>) -> Self {
        Self(CyclicNttSlotInner::Prepared(cache))
    }
}

impl<'a, const D: usize> From<&'a ProverCyclicNttCache<D>> for CyclicNttSlot<'a, D> {
    fn from(cache: &'a ProverCyclicNttCache<D>) -> Self {
        Self(CyclicNttSlotInner::Prover(cache))
    }
}

macro_rules! cyclic_base_accessor {
    ($method:ident, $variant:ident, $k:ident) => {
        pub(crate) fn $method(&self) -> Option<CyclicNttBaseView<'a, $k, D>> {
            match self.0 {
                CyclicNttSlotInner::Prepared(slot) => {
                    let base = slot.$method()?;
                    Some(CyclicNttBaseView {
                        cyclic: base.cyclic()?,
                        backing_bytes: None,
                        device_cache: None,
                        params: base.params(),
                    })
                }
                CyclicNttSlotInner::Prover(ProverCyclicNttCache::$variant { params, cyclic }) => {
                    Some(CyclicNttBaseView {
                        cyclic: cyclic.as_slice(),
                        backing_bytes: cyclic.backing_bytes(),
                        device_cache: cyclic.device_cache(),
                        params,
                    })
                }
                CyclicNttSlotInner::Prover(_) => None,
            }
        }
    };
}

impl<'a, const D: usize> CyclicNttSlot<'a, D> {
    cyclic_base_accessor!(q32_base, Q32, Q32_NUM_PRIMES);
    cyclic_base_accessor!(q64_base, Q64, Q64_NUM_PRIMES);
    cyclic_base_accessor!(q128_base, Q128, Q128_NUM_PRIMES);
}

impl<const D: usize> ProverCyclicNttCache<D> {
    pub(crate) fn cache_bytes(&self) -> usize {
        match self {
            Self::Q32 { cyclic, .. } => size_of_val(cyclic.as_slice()),
            Self::Q64 { cyclic, .. } => size_of_val(cyclic.as_slice()),
            Self::Q128 { cyclic, .. } => size_of_val(cyclic.as_slice()),
        }
    }
}

pub(crate) fn prepare_prover_cyclic_ntt_cache<F: Field + CanonicalEncoding, const D: usize>(
    view: RingMatrixView<'_, F, D>,
) -> Result<ProverCyclicNttCache<D>, AkitaError> {
    let rings = view.as_slice();
    macro_rules! build {
        ($variant:ident, $params:expr) => {{
            let params = $params;
            let cyclic = ProverCyclicRows::from_par_map(rings, |ring| {
                CyclotomicCrtNtt::from_ring_cyclic(ring, &params)
            });
            Ok(ProverCyclicNttCache::$variant { params, cyclic })
        }};
    }
    match select_crt_ntt_params::<F, D>()? {
        ProtocolCrtNttParams::Q32(p) if const { crt_profile_selectable::<F>(CrtNttProfile::Q32) } =>
        {
            build!(Q32, p)
        }
        ProtocolCrtNttParams::Q64(p) if const { crt_profile_selectable::<F>(CrtNttProfile::Q64) } =>
        {
            build!(Q64, p)
        }
        ProtocolCrtNttParams::Q128(p) if const { crt_profile_selectable::<F>(CrtNttProfile::Q128) } =>
        {
            build!(Q128, p)
        }
        _ => Err(unselectable_crt_profile_error::<F>()),
    }
}
