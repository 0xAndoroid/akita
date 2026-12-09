//! CPU backend ownership, setup identity, and proof-session lifecycle.

use crate::arithmetic::{CpuPreparedSetup, PublicMatrixTransforms};
use crate::commitment::shared_inner::InnerRowPool;
use crate::opaque::owned_prefix::CachedSetupPrefix;
use crate::opaque::sumcheck::digit_range::RangeDeviceFactory;
use crate::opaque::sumcheck::relation_range_image::PrefixDeviceFactory;
use crate::opaque::{BackendIdentity, CpuProofSessionHandle, OperationBinding};
use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_error::AkitaError;
use akita_params::{FoldSchedule, OpeningClaimsLayout, SetupPrefixSlotId};
use akita_prover::backend::ProofContext;
use akita_serialization::Valid;
use akita_types::{AkitaExpandedSetup, AkitaSetupSeed};
use core::marker::PhantomData;
use jolt_field::{CanonicalEncoding, Field};
use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

struct BackendStageDevices {
    identity: Weak<BackendIdentity>,
    range_device: Option<Box<dyn Any + Send + Sync>>,
    prefix_device: Option<Box<dyn Any + Send + Sync>>,
}

fn stage_device_registry() -> &'static Mutex<HashMap<u64, BackendStageDevices>> {
    static REGISTRY: OnceLock<Mutex<HashMap<u64, BackendStageDevices>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(super) struct SetupPrefixCache<T> {
    entries: Mutex<BTreeMap<SetupPrefixSlotId, Arc<T>>>,
}

impl<T> Default for SetupPrefixCache<T> {
    fn default() -> Self {
        Self {
            entries: Mutex::new(BTreeMap::new()),
        }
    }
}

impl<T> SetupPrefixCache<T> {
    pub(super) fn snapshot(&self) -> Result<Vec<Arc<T>>, AkitaError> {
        self.entries
            .lock()
            .map(|entries| entries.values().cloned().collect())
            .map_err(|_| AkitaError::Internal("setup prefix cache lock poisoned".into()))
    }

    pub(super) fn get_or_build(
        &self,
        id: &SetupPrefixSlotId,
        derive: impl FnOnce() -> Result<T, AkitaError>,
    ) -> Result<Arc<T>, AkitaError> {
        crate::cache::get_or_build(
            &self.entries,
            "setup prefix cache lock poisoned",
            |cache| cache.get(id).cloned(),
            derive,
            |cache, value| {
                cache.insert(id.clone(), value);
            },
        )
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> Result<usize, AkitaError> {
        self.entries
            .lock()
            .map(|cache| cache.len())
            .map_err(|_| AkitaError::Internal("setup prefix cache lock poisoned".into()))
    }
}

/// Reusable owner of CPU setup resources and independent proof scopes.
///
/// The backend is typed by its base field `F` and extension field `E` only.
/// It stores no schedule catalog: commitment takes the producer family's
/// catalog as an argument, and proof admission takes the consumer's catalog,
/// so one backend can commit groups from several schedule families that share
/// `F` and `E`.
///
/// Prepared-opening handles are linear protocol capabilities and cannot be
/// cloned, even though their immutable backing allocations may be shared
/// internally.
///
/// ```compile_fail
/// use akita_cpu_backend::CpuBackend;
/// use akita_prover::ProverHandleFamily;
/// use jolt_field::Prime128Offset6A23801F;
///
/// type Opening = <CpuBackend<Prime128Offset6A23801F, Prime128Offset6A23801F> as ProverHandleFamily<
///     Prime128Offset6A23801F,
///     Prime128Offset6A23801F,
/// >>::PreparedOpeningHandle;
///
/// fn require_clone<T: Clone>() {}
/// require_clone::<Opening>();
/// ```
pub struct CpuBackend<F: Field, E> {
    identity: Arc<BackendIdentity>,
    prepared: Option<CpuPreparedSetup<F>>,
    max_cached_ring_switch_elements: usize,
    /// One setup-prefix value is retained per slot for the life of this backend.
    /// Overlapping cold acquisitions may derive duplicate candidates without waiting.
    pub(super) setup_prefix_cache: SetupPrefixCache<CachedSetupPrefix<F>>,
    // Scoped to this backend's setup seed. Only live, identical ring rows share storage.
    pub(super) setup_prefix_inner_rows: InnerRowPool<F>,
    extension: PhantomData<fn() -> E>,
}

impl<F: Field, E> core::fmt::Debug for CpuBackend<F, E> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CpuBackend")
            .field("backend_id", &self.identity.backend_id())
            .finish_non_exhaustive()
    }
}

impl<F: Field, E> CpuBackend<F, E> {
    /// Default maximum cached extent for a ring-switch NTT operation.
    pub const DEFAULT_MAX_CACHED_RING_SWITCH_ELEMENTS: usize = 1 << 21;

    /// Own a setup.
    pub fn new(expanded: Arc<AkitaExpandedSetup<F>>) -> Result<Self, AkitaError>
    where
        F: CanonicalEncoding,
    {
        Self::with_ring_switch_cache_limit(expanded, Self::DEFAULT_MAX_CACHED_RING_SWITCH_ELEMENTS)
    }

    /// Create a CPU backend with a ring-switch cache limit.
    ///
    /// Zero streams every supported operation; `usize::MAX` retains all of
    /// them. Commitment scratch is sized automatically for each operation.
    pub fn with_ring_switch_cache_limit(
        expanded: Arc<AkitaExpandedSetup<F>>,
        max_cached_ring_switch_elements: usize,
    ) -> Result<Self, AkitaError>
    where
        F: CanonicalEncoding,
    {
        expanded
            .descriptor
            .check()
            .map_err(|error| AkitaError::InvalidSetup(error.to_string()))?;
        let digest = akita_types::setup_seed_digest(&expanded.descriptor.setup_seed)
            .map_err(|error| AkitaError::InvalidSetup(error.to_string()))?;
        Ok(Self {
            identity: BackendIdentity::new(digest)?,
            prepared: Some(CpuPreparedSetup::new(expanded)),
            max_cached_ring_switch_elements,
            setup_prefix_cache: SetupPrefixCache::default(),
            setup_prefix_inner_rows: InnerRowPool::default(),
            extension: PhantomData,
        })
    }

    fn offer_stage_device(&self, set: impl FnOnce(&mut BackendStageDevices)) {
        let mut guard = stage_device_registry()
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.retain(|_, entry| entry.identity.strong_count() > 0);
        let entry =
            guard
                .entry(self.identity.backend_id())
                .or_insert_with(|| BackendStageDevices {
                    identity: Arc::downgrade(&self.identity),
                    range_device: None,
                    prefix_device: None,
                });
        set(entry);
    }

    fn stage_device<T: Copy + 'static>(
        &self,
        get: impl FnOnce(&BackendStageDevices) -> Option<&(dyn Any + Send + Sync)>,
    ) -> Option<T> {
        let guard = stage_device_registry()
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let entry = guard.get(&self.identity.backend_id())?;
        entry
            .identity
            .ptr_eq(&Arc::downgrade(&self.identity))
            .then(|| get(entry)?.downcast_ref::<T>().copied())
            .flatten()
    }

    /// Installs the optional direct digit-range device for this backend.
    pub fn offer_range_device(&self, factory: RangeDeviceFactory<E>)
    where
        E: 'static,
    {
        self.offer_stage_device(|entry| {
            entry.range_device.get_or_insert_with(|| Box::new(factory));
        });
    }

    /// Installs the optional compact relation-prefix device for this backend.
    pub fn offer_prefix_device(&self, factory: PrefixDeviceFactory<E>)
    where
        E: 'static,
    {
        self.offer_stage_device(|entry| {
            entry.prefix_device.get_or_insert_with(|| Box::new(factory));
        });
    }

    pub(super) fn range_device(&self) -> Option<RangeDeviceFactory<E>>
    where
        E: 'static,
    {
        self.stage_device(|entry| entry.range_device.as_deref())
    }

    pub(super) fn prefix_device(&self) -> Option<PrefixDeviceFactory<E>>
    where
        E: 'static,
    {
        self.stage_device(|entry| entry.prefix_device.as_deref())
    }

    #[cfg(test)]
    pub(crate) fn setup_prefix_cache_len(&self) -> Result<usize, AkitaError> {
        self.setup_prefix_cache.len()
    }

    /// Require the proof schedule to be a row of `schedules` and validate the
    /// opening layout against that row.
    pub(crate) fn validate_proof_configuration<Cfg>(
        schedules: &TrustedScheduleCatalog<Cfg>,
        plan: &FoldSchedule,
        layout: &OpeningClaimsLayout,
    ) -> Result<(), AkitaError>
    where
        Cfg: CommitmentConfig<Field = F, ExtField = E>,
    {
        let row = schedules
            .catalog()
            .rows()
            .find(|row| row.schedule() == plan)
            .ok_or_else(|| {
                AkitaError::UnsupportedSchedule(
                    "proof schedule is absent from the trusted catalog".into(),
                )
            })?;
        row.validate_opening_layout(layout)
    }

    pub(crate) fn prepared(&self) -> Result<&CpuPreparedSetup<F>, AkitaError> {
        self.prepared
            .as_ref()
            .ok_or_else(|| AkitaError::Internal("cpu backend has no owned setup".into()))
    }

    pub(crate) fn owner(&self) -> &Arc<BackendIdentity> {
        &self.identity
    }
    pub(crate) fn owner_id(&self) -> u64 {
        self.identity.backend_id()
    }
    pub(crate) fn validate_context(
        &self,
        session: &CpuProofSessionHandle,
        context: &ProofContext,
    ) -> Result<(), AkitaError> {
        let lease = session.validate_owner(&self.identity)?;
        lease.validate_context(context)
    }
    pub(crate) fn binding(
        &self,
        session: &CpuProofSessionHandle,
        context: &ProofContext,
    ) -> Result<OperationBinding, AkitaError> {
        self.validate_context(session, context)?;
        Ok(OperationBinding::new(
            self.owner_id(),
            context.scope_id(),
            self.identity.setup_digest(),
            context.fold_level(),
            self.identity.next_operation_id()?,
            session.scope_lease(),
        )
        .with_group(context.group_index()))
    }
    pub(crate) fn validate_binding(&self, binding: &OperationBinding) -> Result<(), AkitaError> {
        self.validate_leased_binding(binding, binding.scope_lease())
    }
    pub(crate) fn validate_leased_binding(
        &self,
        binding: &OperationBinding,
        lease: &crate::opaque::ScopeLease,
    ) -> Result<(), AkitaError> {
        binding.validate_owner(
            self.owner_id(),
            self.identity.setup_digest(),
            binding.fold_level(),
        )?;
        lease.validate_owner(&self.identity)?;
        lease.validate(
            binding.scope_id(),
            binding.fold_level(),
            binding.group_index(),
        )
    }
    pub(crate) fn next_binding(
        &self,
        parent: OperationBinding,
    ) -> Result<OperationBinding, AkitaError> {
        self.validate_binding(&parent)?;
        Ok(parent.for_operation(self.identity.next_operation_id()?))
    }
    pub(crate) fn next_level_binding(
        &self,
        parent: OperationBinding,
    ) -> Result<OperationBinding, AkitaError> {
        self.validate_binding(&parent)?;
        let level = parent
            .fold_level()
            .checked_add(1)
            .ok_or_else(|| AkitaError::Internal("fold level overflow".into()))?;
        let next = parent
            .for_level_operation(level, self.identity.next_operation_id()?)
            .with_group(None);
        self.validate_binding(&next)?;
        Ok(next)
    }
    pub fn prewarm_shared_ntt(&self, ring_d: usize) -> Result<(), AkitaError>
    where
        F: CanonicalEncoding,
    {
        self.prepared()?.prewarm_shared_ntt(ring_d)
    }

    pub fn prewarm_shared_ntt_prefix(
        &self,
        ring_d: usize,
        domain: akita_types::NttTransformDomain,
        max_elements: usize,
    ) -> Result<(), AkitaError>
    where
        F: CanonicalEncoding,
    {
        self.prepared()?
            .prewarm_shared_ntt_prefix(ring_d, domain, max_elements)
    }

    pub fn prewarm_digit_mat_vec_device(
        &self,
        ring_d: usize,
        max_elements: usize,
    ) -> Result<(), AkitaError>
    where
        F: CanonicalEncoding,
    {
        self.prepared()?
            .prewarm_digit_mat_vec_device(ring_d, max_elements)
    }

    pub fn snapshot_public_matrix_transforms_with_seed_key(
        &self,
        previous: Option<PublicMatrixTransforms<F>>,
        current_seed_key: Option<(AkitaSetupSeed, usize)>,
    ) -> Result<PublicMatrixTransforms<F>, AkitaError>
    where
        F: CanonicalEncoding,
    {
        self.prepared()?
            .snapshot_public_matrix_transforms_with_seed_key(previous, current_seed_key)
    }

    pub fn reuse_public_matrix_transforms_verified_with_seed_key(
        &self,
        previous: &mut PublicMatrixTransforms<F>,
        current_seed_key: Option<(&AkitaSetupSeed, usize)>,
    ) -> Result<bool, AkitaError>
    where
        F: CanonicalEncoding,
    {
        self.prepared()?
            .reuse_public_matrix_transforms_verified_with_seed_key(previous, current_seed_key)
    }

    /// Release idle shared setup transforms. Active operations retain their resources.
    pub fn trim_caches(&self) -> Result<usize, AkitaError>
    where
        F: CanonicalEncoding,
    {
        #[cfg(test)]
        if self.prepared.is_none() {
            return Ok(0);
        }
        self.prepared()?.drop_built_ntt_slots()
    }

    /// Largest ring-switch operation extent retained as an NTT cache.
    pub const fn max_cached_ring_switch_elements(&self) -> usize {
        self.max_cached_ring_switch_elements
    }

    #[inline]
    pub(crate) fn ntt_operation_uses_cache(
        &self,
        cluster: crate::arithmetic::requirements::NttOperationCluster,
        num_ring_elements: usize,
    ) -> bool {
        let cached = cluster != crate::arithmetic::requirements::NttOperationCluster::RingSwitch
            || num_ring_elements <= self.max_cached_ring_switch_elements;
        tracing::debug!(
            ?cluster,
            num_ring_elements,
            max_cached_ring_switch_elements = self.max_cached_ring_switch_elements,
            cached,
            "CPU NTT execution policy"
        );
        cached
    }
}

#[cfg(test)]
impl<F: Field, E> CpuBackend<F, E> {
    /// Unit-test arithmetic route. It owns no setup, so it cannot import
    /// sources or admit proofs.
    pub(crate) fn for_arithmetic_tests() -> Self {
        Self::with_test_ring_switch_cache_limit(Self::DEFAULT_MAX_CACHED_RING_SWITCH_ELEMENTS)
            .expect("valid arithmetic fixture")
    }
    pub(crate) fn with_test_ring_switch_cache_limit(
        max_cached_ring_switch_elements: usize,
    ) -> Result<Self, AkitaError> {
        Ok(Self {
            identity: BackendIdentity::new([0; 32])?,
            prepared: None,
            max_cached_ring_switch_elements,
            setup_prefix_cache: SetupPrefixCache::default(),
            setup_prefix_inner_rows: InnerRowPool::default(),
            extension: PhantomData,
        })
    }
}

#[cfg(test)]
mod stage_device_tests {
    use super::*;
    use crate::opaque::sumcheck::digit_range::RangeDevice;
    use crate::opaque::sumcheck::relation_range_image::PrefixDevice;
    use crate::sources::packed_digits::PackedDigitsBacking;
    use jolt_field::Prime64Offset59;

    type F = Prime64Offset59;

    fn dummy_range_factory(
        _backing: PackedDigitsBacking<'_>,
        _live_digits: usize,
    ) -> Result<Option<Box<dyn RangeDevice<F>>>, AkitaError> {
        Ok(None)
    }

    fn dummy_prefix_factory(
        _backing: PackedDigitsBacking<'_>,
        _live_digits: usize,
        _coefficient_bits: usize,
    ) -> Result<Option<Box<dyn PrefixDevice<F>>>, AkitaError> {
        Ok(None)
    }

    #[test]
    fn stage_device_side_table_isolates_backends_and_prunes_on_drop() {
        let a = CpuBackend::<F, F>::for_arithmetic_tests();
        let b = CpuBackend::<F, F>::for_arithmetic_tests();
        assert!(a.range_device().is_none());
        assert!(a.prefix_device().is_none());
        assert!(b.range_device().is_none());
        assert!(b.prefix_device().is_none());

        a.offer_range_device(dummy_range_factory);
        a.offer_prefix_device(dummy_prefix_factory);
        assert!(a.range_device().is_some());
        assert!(a.prefix_device().is_some());
        assert!(b.range_device().is_none());
        assert!(b.prefix_device().is_none());

        let a_id = a.identity.backend_id();
        drop(a);
        b.offer_range_device(dummy_range_factory);
        assert!(!stage_device_registry().lock().unwrap().contains_key(&a_id));
    }
}
