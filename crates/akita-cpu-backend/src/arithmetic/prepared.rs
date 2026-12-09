use super::compression_cache::CompressionNttCache;
use super::prover_cyclic_cache::{prepare_prover_cyclic_ntt_cache, ProverCyclicNttCache};
use super::CpuBackend;
use crate::arithmetic::requirements::RoutedNttRequirement;
use crate::kernels::linear::{
    digit_mat_vec_prefix_field_device, selected_crt_i8_capacity_profile, CrtI8CapacityProfile,
    DigitMatVecDevice, DIGIT_MAT_VEC_FIELD_DEVICE,
};
use crate::opaque::ComputeBackendSetup;
use akita_error::AkitaError;
use akita_params::dispatch_for_field;
use akita_types::{
    prepare_ntt_cache, AkitaExpandedSetup, AkitaSetupSeed, NttCacheKey, NttCacheMode,
    NttTransformDomain, PreparedNttCache,
};
use jolt_field::{CanonicalEncoding, Field};
use std::any::Any;
use std::collections::HashMap;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

// Field order guarantees `device_cache` drops strictly before `expanded`.
#[derive(Debug)]
pub(crate) struct PinnedSetupMatrix<F: Field> {
    pub(crate) device_cache: OnceLock<Box<dyn Any + Send + Sync>>,
    pub(crate) expanded: Arc<AkitaExpandedSetup<F>>,
}

impl<F: Field> PinnedSetupMatrix<F> {
    pub(crate) fn new(expanded: Arc<AkitaExpandedSetup<F>>) -> Self {
        Self {
            device_cache: OnceLock::new(),
            expanded,
        }
    }
}

/// CPU-prepared setup keyed by runtime ring dimension.
///
/// NTT caches are keyed by [`NttCacheKey`] and built lazily. Each ring
/// dimension/domain pair retains only its largest requested prefix; a covering
/// value also serves smaller requests. Cold acquisitions may build duplicate
/// candidates without waiting for in-flight builds: slot construction invokes
/// nested Rayon parallel iterators, so blocking a caller on a condition
/// variable deadlocks Rayon workers via work-stealing reentrancy and pool
/// starvation. Diagnostic compression caches remain in a separate namespace.
#[derive(Debug)]
pub struct CpuPreparedSetup<F: Field> {
    pub(crate) expanded: Arc<AkitaExpandedSetup<F>>,
    pub(super) shared_ntt: Mutex<HashMap<NttCacheKey, Arc<ErasedCpuNttCache>>>,
    pub(super) compression_ntt: CompressionNttCache,
    ntt_i8_capacity_by_ring_d: Mutex<HashMap<usize, CrtI8CapacityProfile>>,
    #[cfg(test)]
    pub(super) ntt_slot_build_count: AtomicUsize,
}

// Reserved key `(ring_d, 0, Negacyclic)` stores a per-setup `DeviceRecord` while `CpuPreparedSetup` is frozen.
// Lock order: lock `shared_ntt`, clone `Arc<DeviceRecord>`, unlock `shared_ntt`, then lock `DeviceRecord`.
type DeviceRecord = Mutex<(usize, Option<Arc<dyn DigitMatVecDevice>>)>;

fn device_record_key(ring_d: usize) -> NttCacheKey {
    NttCacheKey {
        ring_d,
        num_ring_elements: 0,
        domain: NttTransformDomain::Negacyclic,
    }
}

fn downcast_device_record(slot: &ErasedCpuNttCache) -> Result<Arc<DeviceRecord>, AkitaError> {
    Arc::clone(&slot.cache)
        .downcast::<DeviceRecord>()
        .map_err(|_| AkitaError::Internal("prepared CPU digit mat-vec record type mismatch".into()))
}

fn get_or_insert_device_record(
    cache: &mut HashMap<NttCacheKey, Arc<ErasedCpuNttCache>>,
    ring_d: usize,
) -> Result<Arc<DeviceRecord>, AkitaError> {
    let key = device_record_key(ring_d);
    if let Some(slot) = cache.get(&key) {
        return downcast_device_record(slot);
    }
    let record: Arc<DeviceRecord> = Arc::new(Mutex::new((0, None)));
    cache.insert(
        key,
        Arc::new(ErasedCpuNttCache {
            ring_d,
            cache_bytes: 0,
            cache: Arc::clone(&record) as Arc<dyn Any + Send + Sync>,
        }),
    );
    Ok(record)
}

pub struct PublicMatrixTransforms<F: Field> {
    seed: AkitaSetupSeed,
    expanded: Arc<AkitaExpandedSetup<F>>,
    ntt: HashMap<NttCacheKey, Arc<ErasedCpuNttCache>>,
    devices: HashMap<usize, (usize, Arc<dyn DigitMatVecDevice>)>,
    verified_for: Option<Weak<AkitaExpandedSetup<F>>>,
    seed_derived_key: Option<(AkitaSetupSeed, usize)>,
}

impl<F: Field> PublicMatrixTransforms<F> {
    fn matches_with_seed_key(
        &self,
        expanded: &AkitaExpandedSetup<F>,
        current_seed_key: Option<(&AkitaSetupSeed, usize)>,
    ) -> bool {
        if self.seed != expanded.descriptor().setup_seed {
            return false;
        }
        let lhs = self.expanded.shared_matrix().as_field_slice();
        let rhs = expanded.shared_matrix().as_field_slice();
        if lhs.len() != rhs.len() {
            return false;
        }
        if let (Some((prev_seed, prev_len)), Some((curr_seed, curr_len))) =
            (&self.seed_derived_key, current_seed_key)
        {
            if prev_seed == curr_seed
                && *prev_len == curr_len
                && curr_seed == &self.seed
                && curr_len == lhs.len()
            {
                return true;
            }
        }
        #[cfg(feature = "parallel")]
        {
            const CHUNK: usize = 16_384;
            if lhs.len() > CHUNK {
                use rayon::prelude::*;
                return lhs
                    .par_chunks(CHUNK)
                    .zip(rhs.par_chunks(CHUNK))
                    .all(|(a, b)| a == b);
            }
        }
        lhs == rhs
    }
}

pub(super) struct ErasedCpuNttCache {
    pub(super) ring_d: usize,
    pub(super) cache_bytes: usize,
    pub(super) cache: Arc<dyn Any + Send + Sync>,
}

impl core::fmt::Debug for ErasedCpuNttCache {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("ErasedCpuNttCache")
            .field("ring_d", &self.ring_d)
            .field("cache_bytes", &self.cache_bytes)
            .finish_non_exhaustive()
    }
}

/// CRT/NTT profile and universal i8 capacity metadata for a prepared setup.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PreparedCrtNttProfile {
    /// Stable profile identifier used by benchmark/report tooling.
    pub profile_id: &'static str,
    /// Number of CRT primes in the selected profile.
    pub num_primes: usize,
    /// Maximum bit length of a CRT prime modulus.
    pub prime_modulus_bits: u32,
    /// Signed storage width used by the CRT NTT representation.
    pub limb_bits: u32,
    /// Largest balanced i8 log basis accepted by prover i8 kernels.
    pub max_i8_log_basis: u32,
    /// Safe accumulation width for balanced i8 digits at `max_i8_log_basis`.
    pub balanced_digit_safe_width: usize,
    /// Safe accumulation width for raw signed i8 recursive-witness inputs.
    pub raw_i8_safe_width: usize,
}

/// One initialized exact-prefix NTT cache entry for diagnostics and profiling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PreparedNttCacheMetric {
    /// Exact cache identity.
    pub key: NttCacheKey,
    /// Bytes used by materialized transform vectors, excluding map metadata.
    pub cache_bytes: usize,
}

impl From<CrtI8CapacityProfile> for PreparedCrtNttProfile {
    fn from(profile: CrtI8CapacityProfile) -> Self {
        Self {
            profile_id: profile.profile_id,
            num_primes: profile.num_primes,
            prime_modulus_bits: profile.prime_modulus_bits,
            limb_bits: profile.limb_bits,
            max_i8_log_basis: profile.max_i8_log_basis,
            balanced_digit_safe_width: profile.balanced_digit_safe_width,
            raw_i8_safe_width: profile.raw_i8_safe_width,
        }
    }
}

type DigitMatVecBuildFn<'a> =
    &'a dyn Fn() -> Result<Option<Arc<dyn DigitMatVecDevice>>, AkitaError>;

impl<F: Field + CanonicalEncoding> CpuPreparedSetup<F> {
    /// Expanded setup backing source-specific CPU commitment kernels.
    pub fn expanded(&self) -> &AkitaExpandedSetup<F> {
        &self.expanded
    }

    pub(crate) fn new(expanded: Arc<AkitaExpandedSetup<F>>) -> Self {
        Self {
            expanded,
            shared_ntt: Mutex::new(HashMap::new()),
            compression_ntt: CompressionNttCache::default(),
            ntt_i8_capacity_by_ring_d: Mutex::new(HashMap::new()),
            #[cfg(test)]
            ntt_slot_build_count: AtomicUsize::new(0),
        }
    }

    pub(crate) fn snapshot_public_matrix_transforms_with_seed_key(
        &self,
        previous: Option<PublicMatrixTransforms<F>>,
        current_seed_key: Option<(AkitaSetupSeed, usize)>,
    ) -> Result<PublicMatrixTransforms<F>, AkitaError> {
        let mut ntt = self
            .shared_ntt
            .lock()
            .map_err(|_| AkitaError::Internal("NTT cache lock poisoned".into()))?
            .clone();
        let mut devices = HashMap::new();
        for (key, slot) in &ntt {
            if key.num_ring_elements == 0 && key.domain == NttTransformDomain::Negacyclic {
                let record = downcast_device_record(slot)?;
                let entry = record.lock().map_err(|_| {
                    AkitaError::Internal("digit mat-vec device lock poisoned".into())
                })?;
                if let Some(device) = entry.1.as_ref() {
                    devices.insert(key.ring_d, (entry.0, Arc::clone(device)));
                }
            }
        }
        ntt.retain(|key, _| key.num_ring_elements > 0);
        let validated_key = current_seed_key.filter(|(seed, len)| {
            seed == &self.expanded.descriptor().setup_seed
                && *len == self.expanded.shared_matrix().as_field_slice().len()
        });
        let self_expanded = Arc::downgrade(&self.expanded);
        let (seed, expanded) = match previous.filter(|cache| {
            cache
                .verified_for
                .as_ref()
                .is_some_and(|verified| verified.ptr_eq(&self_expanded))
                || cache.matches_with_seed_key(
                    &self.expanded,
                    validated_key.as_ref().map(|(seed, len)| (seed, *len)),
                )
        }) {
            Some(cache) => (cache.seed, cache.expanded),
            None => (
                self.expanded.descriptor().setup_seed.clone(),
                Arc::clone(&self.expanded),
            ),
        };
        Ok(PublicMatrixTransforms {
            seed,
            expanded,
            ntt,
            devices,
            verified_for: None,
            seed_derived_key: validated_key,
        })
    }

    pub(crate) fn reuse_public_matrix_transforms_verified_with_seed_key(
        &self,
        previous: &mut PublicMatrixTransforms<F>,
        current_seed_key: Option<(&AkitaSetupSeed, usize)>,
    ) -> Result<bool, AkitaError> {
        let matched = self.reuse_public_matrix_transforms_inner(previous, current_seed_key)?;
        if matched {
            previous.verified_for = Some(Arc::downgrade(&self.expanded));
        }
        Ok(matched)
    }

    fn reuse_public_matrix_transforms_inner(
        &self,
        previous: &PublicMatrixTransforms<F>,
        current_seed_key: Option<(&AkitaSetupSeed, usize)>,
    ) -> Result<bool, AkitaError> {
        if !previous.matches_with_seed_key(&self.expanded, current_seed_key) {
            return Ok(false);
        }

        for &key in previous.ntt.keys() {
            let profile =
                dispatch_for_field!(ProtocolDispatchSlot::Ntt, F, key.ring_d, |RING_D| {
                    selected_crt_i8_capacity_profile::<F, RING_D>()
                })?;
            record_ntt_profile_on_prepared(self, key, profile)?;
        }
        let mut retired = Vec::new();
        let mut device_updates = Vec::with_capacity(previous.devices.len());
        {
            let mut ntt = self
                .shared_ntt
                .lock()
                .map_err(|_| AkitaError::Internal("NTT cache lock poisoned".into()))?;
            for (&key, slot) in &previous.ntt {
                let same_transform = |cached: &NttCacheKey| {
                    cached.ring_d == key.ring_d && cached.domain == key.domain
                };
                if !ntt.keys().any(|cached| {
                    same_transform(cached) && cached.num_ring_elements >= key.num_ring_elements
                }) {
                    ntt.retain(|cached, existing| {
                        let keep = !same_transform(cached) || cached.num_ring_elements == 0;
                        if !keep {
                            retired.push(Arc::clone(existing));
                        }
                        keep
                    });
                    ntt.insert(key, Arc::clone(slot));
                }
            }
            for (&ring_d, (covered, device)) in &previous.devices {
                let record = get_or_insert_device_record(&mut ntt, ring_d)?;
                device_updates.push((record, *covered, Arc::clone(device)));
            }
        }
        drop(retired);
        for (record, covered, device) in device_updates {
            let mut entry = record
                .lock()
                .map_err(|_| AkitaError::Internal("digit mat-vec device lock poisoned".into()))?;
            if entry.0 <= covered {
                *entry = (covered, Some(device));
            }
        }
        Ok(true)
    }

    #[cfg(test)]
    pub(crate) fn ntt_slot_build_count(&self) -> usize {
        self.ntt_slot_build_count.load(Ordering::Relaxed)
    }

    fn with_shared_ntt_slot<T: 'static, const D: usize, R>(
        &self,
        key: NttCacheKey,
        f: impl FnOnce(&T) -> Result<R, AkitaError>,
    ) -> Result<R, AkitaError> {
        let required = key.num_field_elements()?;
        if required > self.expanded.shared_matrix.num_field_elements() {
            return Err(AkitaError::InvalidSetup(format!(
                "NTT prefix requires {required} field elements but setup has {}",
                self.expanded.shared_matrix.num_field_elements()
            )));
        }
        let slot = prepare_ntt_slot_on_prepared(self, key)?;
        if slot.ring_d != D {
            return Err(AkitaError::Internal(format!(
                "prepared CPU NTT ring_d mismatch: stored {}, requested {D}",
                slot.ring_d
            )));
        }
        let typed = slot
            .cache
            .downcast_ref::<T>()
            .ok_or_else(|| AkitaError::Internal("prepared CPU NTT type mismatch".into()))?;
        f(typed)
    }

    pub(crate) fn with_shared_ntt<const D: usize, R>(
        &self,
        key: NttCacheKey,
        f: impl FnOnce(&PreparedNttCache<D>) -> Result<R, AkitaError>,
    ) -> Result<R, AkitaError> {
        if key.ring_d != D {
            return Err(AkitaError::InvalidSetup(
                "NTT prefix requirement ring dimension does not match kernel".into(),
            ));
        }
        self.with_shared_ntt_slot::<PreparedNttCache<D>, D, R>(key, f)
    }

    pub(crate) fn with_shared_cyclic_ntt<const D: usize, R>(
        &self,
        key: NttCacheKey,
        f: impl FnOnce(&ProverCyclicNttCache<D>) -> Result<R, AkitaError>,
    ) -> Result<R, AkitaError> {
        if key.ring_d != D || key.domain != NttTransformDomain::Cyclic {
            return Err(AkitaError::InvalidSetup(
                "cyclic NTT prefix requirement does not match kernel".into(),
            ));
        }
        self.with_shared_ntt_slot::<ProverCyclicNttCache<D>, D, R>(key, f)
    }

    pub(super) fn with_compression_ntt<const D: usize, R>(
        &self,
        input_width: usize,
        domains: super::compression_cache::CompressionNttDomains,
        f: impl FnOnce(&PreparedNttCache<D>) -> Result<R, AkitaError>,
    ) -> Result<R, AkitaError> {
        self.compression_ntt
            .with_ntt(self.expanded.as_ref(), input_width, domains, f)
    }

    /// In-memory byte footprint of all shared setup NTT caches.
    #[cfg(test)]
    pub(crate) fn shared_ntt_cache_bytes(&self) -> usize {
        self.shared_ntt
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|slot| slot.cache_bytes)
            .sum()
    }

    pub(crate) fn digit_mat_vec_device(
        &self,
        ring_d: usize,
        num_elements: usize,
        build: Option<DigitMatVecBuildFn<'_>>,
    ) -> Result<Option<Arc<dyn DigitMatVecDevice>>, AkitaError> {
        let record = {
            let mut cache = self
                .shared_ntt
                .lock()
                .map_err(|_| AkitaError::Internal("NTT cache lock poisoned".into()))?;
            let key = device_record_key(ring_d);
            if let Some(slot) = cache.get(&key) {
                downcast_device_record(slot)?
            } else {
                if build.is_none() {
                    return Ok(None);
                }
                get_or_insert_device_record(&mut cache, ring_d)?
            }
        };
        let mut entry = record
            .lock()
            .map_err(|_| AkitaError::Internal("digit mat-vec device lock poisoned".into()))?;
        if entry.0 >= num_elements {
            return Ok(entry.1.clone());
        }
        let Some(build) = build else {
            return Ok(None);
        };
        let device = build()?;
        *entry = (num_elements, device.clone());
        Ok(device)
    }

    /// Drop built shared-matrix NTT slots and return their byte footprint.
    ///
    /// Compression transforms remain resident. Active readers keep released
    /// slots alive through their `Arc`; callers that need an empty cache must
    /// invoke this at a quiescent lifecycle boundary.
    pub(crate) fn drop_built_ntt_slots(&self) -> Result<usize, AkitaError> {
        let mut freed = 0usize;
        let mut cache = self
            .shared_ntt
            .lock()
            .map_err(|_| AkitaError::Internal("NTT cache lock poisoned".into()))?;
        for slot in cache.values() {
            freed = freed.checked_add(slot.cache_bytes).ok_or_else(|| {
                AkitaError::Internal("released shared matrix NTT cache bytes overflow".into())
            })?;
        }
        let retired = std::mem::take(&mut *cache);
        drop(cache);
        drop(retired);
        if freed > 0 {
            tracing::info!(freed_bytes = freed, "dropped built shared matrix NTT slots");
        }
        Ok(freed)
    }

    /// Initialized shared NTT cache entries in deterministic reporting order.
    pub(crate) fn shared_ntt_cache_metrics(
        &self,
    ) -> Result<Vec<PreparedNttCacheMetric>, AkitaError> {
        let cache = self
            .shared_ntt
            .lock()
            .map_err(|_| AkitaError::Internal("NTT cache lock poisoned".into()))?;
        let mut metrics = cache
            .iter()
            .filter(|(key, _)| key.num_ring_elements > 0)
            .map(|(key, slot)| PreparedNttCacheMetric {
                key: *key,
                cache_bytes: slot.cache_bytes,
            })
            .collect::<Vec<_>>();
        metrics.sort_by_key(|metric| {
            let domain = match metric.key.domain {
                NttTransformDomain::Negacyclic => 0,
                NttTransformDomain::Cyclic => 1,
                NttTransformDomain::I16TailBothTransforms => 2,
                NttTransformDomain::ExactNegacyclicI16 { .. } => 3,
            };
            (metric.key.ring_d, domain, metric.key.num_ring_elements)
        });
        Ok(metrics)
    }

    /// In-memory byte footprint of exact-prefix compression NTT caches.
    pub(crate) fn compression_ntt_cache_bytes(&self) -> usize {
        self.compression_ntt.cache_bytes()
    }

    /// Complete in-memory byte footprint of all CPU NTT caches.
    #[cfg(test)]
    pub(crate) fn ntt_cache_bytes(&self) -> Result<usize, AkitaError> {
        self.shared_ntt_cache_bytes()
            .checked_add(self.compression_ntt_cache_bytes())
            .ok_or_else(|| AkitaError::InvalidSetup("CPU NTT cache bytes overflow".into()))
    }

    /// CRT/NTT profile and universal i8 capacity metadata for ring degree `D`.
    pub(crate) fn shared_ntt_profile(
        &self,
        ring_d: usize,
    ) -> Result<PreparedCrtNttProfile, AkitaError> {
        self.ntt_i8_capacity_by_ring_d
            .lock()
            .map_err(|_| AkitaError::Internal("NTT profile lock poisoned".into()))?
            .get(&ring_d)
            .copied()
            .map(Into::into)
            .ok_or_else(|| {
                AkitaError::InvalidSetup(format!(
                    "prepared setup has no CRT/i8 capacity profile for ring_d={ring_d}"
                ))
            })
    }
}

fn build_ntt_slot_for_key<F: Field + CanonicalEncoding>(
    expanded: &AkitaExpandedSetup<F>,
    key: NttCacheKey,
) -> Result<ErasedCpuNttCache, AkitaError> {
    dispatch_for_field!(ProtocolDispatchSlot::Ntt, F, key.ring_d, |RING_D| {
        let view = expanded
            .shared_matrix()
            .ring_view::<RING_D>(1, key.num_ring_elements)?;
        if key.domain == NttTransformDomain::Cyclic {
            let cache = Arc::new(prepare_prover_cyclic_ntt_cache(view)?);
            return Ok(ErasedCpuNttCache {
                ring_d: RING_D,
                cache_bytes: cache.cache_bytes(),
                cache,
            });
        }
        let mode = match key.domain {
            NttTransformDomain::Negacyclic => NttCacheMode::Negacyclic,
            NttTransformDomain::Cyclic => unreachable!("handled above"),
            NttTransformDomain::I16TailBothTransforms => NttCacheMode::I16TailBothTransforms,
            NttTransformDomain::ExactNegacyclicI16 {
                width,
                rhs_abs_bound,
            } => NttCacheMode::ExactNegacyclic {
                width,
                rhs_abs_bound,
            },
        };
        let cache = Arc::new(prepare_ntt_cache(view, mode)?);
        Ok(ErasedCpuNttCache {
            ring_d: RING_D,
            cache_bytes: cache.cache_bytes(),
            cache,
        })
    })
}

fn record_ntt_profile_on_prepared<F: Field>(
    prepared: &CpuPreparedSetup<F>,
    key: NttCacheKey,
    profile: CrtI8CapacityProfile,
) -> Result<(), AkitaError> {
    prepared
        .ntt_i8_capacity_by_ring_d
        .lock()
        .map_err(|_| AkitaError::Internal("NTT profile lock poisoned".into()))?
        .entry(key.ring_d)
        .or_insert(profile);
    Ok(())
}

fn prepare_ntt_slot_on_prepared<F: Field + CanonicalEncoding>(
    prepared: &CpuPreparedSetup<F>,
    requested_key: NttCacheKey,
) -> Result<Arc<ErasedCpuNttCache>, AkitaError> {
    if requested_key.num_ring_elements == 0 {
        return Err(AkitaError::InvalidSetup(
            "NTT cache key must request at least one ring element".into(),
        ));
    }
    let profile = dispatch_for_field!(
        ProtocolDispatchSlot::Ntt,
        F,
        requested_key.ring_d,
        |RING_D| selected_crt_i8_capacity_profile::<F, RING_D>()
    )?;
    let mut retired = Vec::new();
    let slot = crate::cache::get_or_build(
        &prepared.shared_ntt,
        "NTT cache lock poisoned",
        |cache| {
            cache
                .iter()
                .filter(|(key, _)| {
                    key.ring_d == requested_key.ring_d
                        && key.domain == requested_key.domain
                        && key.num_ring_elements >= requested_key.num_ring_elements
                })
                .min_by_key(|(key, _)| key.num_ring_elements)
                .map(|(_, slot)| Arc::clone(slot))
        },
        || {
            #[cfg(test)]
            {
                prepared
                    .ntt_slot_build_count
                    .fetch_add(1, Ordering::Relaxed);
                crate::cache::tests::run_build_hook()?;
            }
            build_ntt_slot_for_key(prepared.expanded.as_ref(), requested_key)
        },
        |cache, candidate| {
            cache.insert(requested_key, candidate);
            cache.retain(|key, slot| {
                let keep = key.ring_d != requested_key.ring_d
                    || key.domain != requested_key.domain
                    || key.num_ring_elements == 0
                    || key.num_ring_elements >= requested_key.num_ring_elements;
                if !keep {
                    retired.push(Arc::clone(slot));
                }
                keep
            });
        },
    )?;
    drop(retired);
    record_ntt_profile_on_prepared(prepared, requested_key, profile)?;
    Ok(slot)
}

impl<F: Field + CanonicalEncoding> CpuPreparedSetup<F> {
    pub(crate) fn prewarm_digit_mat_vec_device(
        &self,
        ring_d: usize,
        max_elements: usize,
    ) -> Result<(), AkitaError> {
        let num_ring_elements =
            (self.expanded.shared_matrix.num_field_elements() / ring_d).min(max_elements);
        let Some(&field_factory) = DIGIT_MAT_VEC_FIELD_DEVICE.get() else {
            return Ok(());
        };
        if num_ring_elements == 0 {
            return Ok(());
        }
        dispatch_for_field!(ProtocolDispatchSlot::Ntt, F, ring_d, |RING_D| {
            let _ = self.digit_mat_vec_device(
                RING_D,
                num_ring_elements,
                Some(&|| {
                    digit_mat_vec_prefix_field_device::<F, RING_D>(
                        self.expanded.as_ref(),
                        num_ring_elements,
                        field_factory,
                    )
                }),
            )?;
            Ok(())
        })
    }

    /// Build one transform of the first `max_elements` shared-matrix
    /// elements at ring dimension `ring_d`, or of as many as the matrix has.
    /// A later request within that prefix does not rebuild it.
    pub(crate) fn prewarm_shared_ntt_prefix(
        &self,
        ring_d: usize,
        domain: NttTransformDomain,
        max_elements: usize,
    ) -> Result<(), AkitaError> {
        let num_ring_elements =
            (self.expanded.shared_matrix.num_field_elements() / ring_d).min(max_elements);
        if num_ring_elements == 0 {
            return Ok(());
        }
        ensure_ntt_slot_on_prepared(
            self,
            NttCacheKey {
                ring_d,
                num_ring_elements,
                domain,
            },
        )
    }

    /// Build the negacyclic and cyclic transforms of the whole shared matrix
    /// at ring dimension `ring_d`. Every later request at that dimension is a
    /// prefix of these slots, so none rebuilds one.
    pub(crate) fn prewarm_shared_ntt(&self, ring_d: usize) -> Result<(), AkitaError> {
        let num_ring_elements = self.expanded.shared_matrix.num_field_elements() / ring_d;
        if num_ring_elements == 0 {
            return Ok(());
        }
        // Fast hit check: skip thread-scope spawn when both domains already
        // cover the whole shared matrix (the warm-proof path after transform reuse).
        {
            let slots = self
                .shared_ntt
                .lock()
                .map_err(|_| AkitaError::Internal("NTT cache lock poisoned".into()))?;
            let covered = |domain| {
                slots.keys().any(|cached| {
                    cached.ring_d == ring_d
                        && cached.domain == domain
                        && cached.num_ring_elements >= num_ring_elements
                })
            };
            if covered(NttTransformDomain::Negacyclic) && covered(NttTransformDomain::Cyclic) {
                return Ok(());
            }
        }
        let build = |domain| {
            ensure_ntt_slot_on_prepared(
                self,
                NttCacheKey {
                    ring_d,
                    num_ring_elements,
                    domain,
                },
            )
        };
        std::thread::scope(|scope| {
            let cyclic = scope.spawn(|| build(NttTransformDomain::Cyclic));
            build(NttTransformDomain::Negacyclic)?;
            match cyclic.join() {
                Ok(res) => res,
                Err(payload) => std::panic::resume_unwind(payload),
            }
        })
    }
}

fn ensure_ntt_slot_on_prepared<F: Field + CanonicalEncoding>(
    prepared: &CpuPreparedSetup<F>,
    key: NttCacheKey,
) -> Result<(), AkitaError> {
    prepare_ntt_slot_on_prepared(prepared, key).map(|_| ())
}

pub(super) fn validate_digit_row_request(
    row_len: usize,
    row_width: usize,
    total_ring_elements: usize,
) -> Result<(), AkitaError> {
    if row_width == 0 {
        return Err(AkitaError::InvalidSetup(
            "prepared setup row width must be nonzero".to_string(),
        ));
    }
    let required = row_len.checked_mul(row_width).ok_or_else(|| {
        AkitaError::InvalidSetup(format!(
            "digit row request overflows: row_len={row_len} row_width={row_width}"
        ))
    })?;
    if required > total_ring_elements {
        return Err(AkitaError::InvalidSetup(format!(
            "digit row request needs {required} setup ring elements but prepared setup has {total_ring_elements}"
        )));
    }
    Ok(())
}

impl<F, E> ComputeBackendSetup<F> for CpuBackend<F, E>
where
    F: Field + CanonicalEncoding,
{
    type PreparedSetup = CpuPreparedSetup<F>;

    #[cfg(test)]
    fn prepare_expanded(
        &self,
        expanded: Arc<AkitaExpandedSetup<F>>,
    ) -> Result<Self::PreparedSetup, AkitaError> {
        Ok(CpuPreparedSetup::new(expanded))
    }

    fn ensure_ntt_slot(
        &self,
        prepared: &Self::PreparedSetup,
        key: NttCacheKey,
    ) -> Result<(), AkitaError> {
        ensure_ntt_slot_on_prepared(prepared, key)
    }

    fn ntt_requirement_is_cached(
        &self,
        _prepared: &Self::PreparedSetup,
        requirement: RoutedNttRequirement,
    ) -> Result<bool, AkitaError> {
        Ok(self.ntt_operation_uses_cache(requirement.cluster, requirement.routing_extent))
    }

    #[cfg(test)]
    fn release_built_ntt_slots(&self, prepared: &Self::PreparedSetup) -> Result<usize, AkitaError> {
        prepared.drop_built_ntt_slots()
    }

    fn prepared_expanded_setup<'a>(
        &self,
        prepared: &'a Self::PreparedSetup,
    ) -> &'a AkitaExpandedSetup<F> {
        prepared.expanded.as_ref()
    }
}
